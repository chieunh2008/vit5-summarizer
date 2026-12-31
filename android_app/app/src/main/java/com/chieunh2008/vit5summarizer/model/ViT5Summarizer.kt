package com.chieunh2008.vit5summarizer.model

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.chieunh2008.vit5summarizer.tokenizer.ViT5Tokenizer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.text.Normalizer
import kotlin.coroutines.coroutineContext

data class SummaryResult(
    val summary: String,
    val inputTokens: Int,
    val outputTokens: Int,
    val elapsedSeconds: Double,
    val chunksProcessed: Int = 1,
    val keywordOverlap: Double = 1.0,
    val warning: String? = null,
)

/**
 * Standalone ViT5 Vietnamese text summarization model powered by ONNX Runtime Android.
 * Mirrors `vit5_summarizer/model.py`:
 *  - 1024-token context window + automatic overlapping chunking for long texts
 *  - KV-cache merged decoder
 *  - Repetition penalty, no-repeat n-gram blocking, min_new_tokens
 *  - Off-topic keyword-overlap detection with automatic fallback retry
 */
class ViT5Summarizer private constructor(
    private val env: OrtEnvironment,
    private val encoderSession: OrtSession,
    private val decoderSession: OrtSession,
    private val tokenizer: ViT5Tokenizer,
) : Closeable {

    suspend fun summarize(
        text: String,
        maxNewTokens: Int = 256,
        minNewTokens: Int = 20,
        repetitionPenalty: Float = 1.25f,
        noRepeatNgramSize: Int = 3,
        maxInputTokens: Int = 1024,
        chunkSize: Int = 800,
        chunkOverlap: Int = 100,
        minKeywordOverlap: Double = 0.25,
    ): SummaryResult = withContext(Dispatchers.Default) {
        val cleaned = text.trim()
        if (cleaned.isEmpty()) {
            return@withContext SummaryResult("", 0, 0, 0.0)
        }

        val startNs = System.nanoTime()
        val fullTokens = tokenizer.encode(formatPrompt(cleaned), addEos = true, maxLength = 100_000).size

        if (fullTokens > maxInputTokens) {
            return@withContext summarizeLongText(
                cleaned = cleaned,
                fullTokens = fullTokens,
                maxNewTokens = maxNewTokens,
                minNewTokens = minNewTokens,
                repetitionPenalty = repetitionPenalty,
                noRepeatNgramSize = noRepeatNgramSize,
                maxInputTokens = maxInputTokens,
                chunkSize = chunkSize,
                chunkOverlap = chunkOverlap,
                minKeywordOverlap = minKeywordOverlap,
                startNs = startNs,
            )
        }

        val res = summarizeWithFallback(
            text = cleaned,
            maxNewTokens = maxNewTokens,
            minNewTokens = minNewTokens,
            repetitionPenalty = repetitionPenalty,
            noRepeatNgramSize = noRepeatNgramSize,
            maxInputTokens = maxInputTokens,
            minKeywordOverlap = minKeywordOverlap,
        )
        res.copy(elapsedSeconds = (System.nanoTime() - startNs) / 1_000_000_000.0)
    }

    private suspend fun summarizeLongText(
        cleaned: String,
        fullTokens: Int,
        maxNewTokens: Int,
        minNewTokens: Int,
        repetitionPenalty: Float,
        noRepeatNgramSize: Int,
        maxInputTokens: Int,
        chunkSize: Int,
        chunkOverlap: Int,
        minKeywordOverlap: Double,
        startNs: Long,
    ): SummaryResult {
        val chunks = splitIntoChunks(cleaned, chunkSize, chunkOverlap)
        if (chunks.size <= 1) {
            val res = summarizeWithFallback(
                text = cleaned,
                maxNewTokens = maxNewTokens,
                minNewTokens = minNewTokens,
                repetitionPenalty = repetitionPenalty,
                noRepeatNgramSize = noRepeatNgramSize,
                maxInputTokens = maxInputTokens,
                minKeywordOverlap = minKeywordOverlap,
            )
            return res.copy(elapsedSeconds = (System.nanoTime() - startNs) / 1_000_000_000.0)
        }

        val perChunkMax = maxNewTokens.coerceIn(96, 160)
        val perChunkMin = minNewTokens.coerceAtMost(20)
        val partials = ArrayList<String>(chunks.size)
        for (chunk in chunks) {
            coroutineContext.ensureActive()
            val cRes = summarizeWithFallback(
                text = chunk,
                maxNewTokens = perChunkMax,
                minNewTokens = perChunkMin,
                repetitionPenalty = repetitionPenalty,
                noRepeatNgramSize = noRepeatNgramSize,
                maxInputTokens = maxInputTokens,
                minKeywordOverlap = minKeywordOverlap,
            )
            if (cRes.summary.isNotBlank()) partials.add(cRes.summary)
        }

        val combined = partials.joinToString(" ").trim()
        val finalRes = summarizeWithFallback(
            text = combined,
            maxNewTokens = maxNewTokens,
            minNewTokens = minNewTokens,
            repetitionPenalty = repetitionPenalty,
            noRepeatNgramSize = noRepeatNgramSize,
            maxInputTokens = maxInputTokens,
            minKeywordOverlap = minKeywordOverlap,
        )
        val overlap = computeKeywordOverlap(cleaned, finalRes.summary)
        val warning = if (overlap < minKeywordOverlap) {
            "Cảnh báo: Bản tóm tắt có độ trùng khớp từ khóa thấp (${(overlap * 100).toInt()}%) so với văn bản gốc."
        } else null

        return SummaryResult(
            summary = finalRes.summary,
            inputTokens = fullTokens,
            outputTokens = finalRes.outputTokens,
            elapsedSeconds = (System.nanoTime() - startNs) / 1_000_000_000.0,
            chunksProcessed = chunks.size,
            keywordOverlap = overlap,
            warning = warning,
        )
    }

    private suspend fun summarizeWithFallback(
        text: String,
        maxNewTokens: Int,
        minNewTokens: Int,
        repetitionPenalty: Float,
        noRepeatNgramSize: Int,
        maxInputTokens: Int,
        minKeywordOverlap: Double,
    ): SummaryResult {
        val primary = summarizeSingleChunk(
            text = text,
            maxNewTokens = maxNewTokens,
            minNewTokens = minNewTokens,
            repetitionPenalty = repetitionPenalty,
            noRepeatNgramSize = noRepeatNgramSize,
            maxInputTokens = maxInputTokens,
        )
        val primaryOverlap = computeKeywordOverlap(text, primary.summary)
        if (primaryOverlap >= minKeywordOverlap) {
            return primary.copy(keywordOverlap = primaryOverlap)
        }

        val retry = summarizeSingleChunk(
            text = text,
            maxNewTokens = (maxNewTokens + 64).coerceIn(256, 384),
            minNewTokens = minNewTokens.coerceAtMost(16),
            repetitionPenalty = (repetitionPenalty - 0.15f).coerceIn(1.0f, 1.1f),
            noRepeatNgramSize = if (noRepeatNgramSize >= 3) 2 else noRepeatNgramSize,
            maxInputTokens = maxInputTokens,
        )
        val retryOverlap = computeKeywordOverlap(text, retry.summary)

        val best = if (retryOverlap > primaryOverlap) {
            retry.copy(keywordOverlap = retryOverlap)
        } else {
            primary.copy(keywordOverlap = primaryOverlap)
        }

        return if (best.keywordOverlap < minKeywordOverlap) {
            best.copy(
                warning = "Cảnh báo: Bản tóm tắt có độ trùng khớp từ khóa thấp (${(best.keywordOverlap * 100).toInt()}%) so với văn bản gốc."
            )
        } else {
            best
        }
    }

    private suspend fun summarizeSingleChunk(
        text: String,
        maxNewTokens: Int,
        minNewTokens: Int,
        repetitionPenalty: Float,
        noRepeatNgramSize: Int,
        maxInputTokens: Int,
    ): SummaryResult {
        val startNs = System.nanoTime()
        val prompt = formatPrompt(text)
        val inputIds = tokenizer.encode(prompt, addEos = true, maxLength = maxInputTokens)
        val seqLen = inputIds.size
        val attentionMask = LongArray(seqLen) { 1L }

        val inputIdsTensor = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(inputIds),
            longArrayOf(1L, seqLen.toLong()),
        )
        val attentionMaskTensor = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(attentionMask),
            longArrayOf(1L, seqLen.toLong()),
        )

        var encoderResult: OrtSession.Result? = null
        val generated = ArrayList<Int>(maxNewTokens + 1).apply { add(DECODER_START_TOKEN_ID) }

        try {
            encoderResult = encoderSession.run(
                mapOf(
                    "input_ids" to inputIdsTensor,
                    "attention_mask" to attentionMaskTensor,
                )
            )
            val encoderHiddenTensor = encoderResult.get(0) as OnnxTensor

            val emptyKvShape = longArrayOf(1L, NUM_HEADS.toLong(), 0L, HEAD_DIM.toLong())
            val emptyKvTensor = OnnxTensor.createTensor(env, FloatBuffer.allocate(0), emptyKvShape)

            val pastDecK = arrayOfNulls<OnnxTensor>(NUM_DECODER_LAYERS)
            val pastDecV = arrayOfNulls<OnnxTensor>(NUM_DECODER_LAYERS)
            val pastEncK = arrayOfNulls<OnnxTensor>(NUM_DECODER_LAYERS)
            val pastEncV = arrayOfNulls<OnnxTensor>(NUM_DECODER_LAYERS)

            var step0Result: OrtSession.Result? = null
            var prevStepResult: OrtSession.Result? = null

            try {
                for (step in 0 until maxNewTokens) {
                    coroutineContext.ensureActive()

                    val decInputTensor = OnnxTensor.createTensor(
                        env,
                        LongBuffer.wrap(longArrayOf(generated.last().toLong())),
                        longArrayOf(1L, 1L),
                    )
                    val useCacheTensor = OnnxTensor.createTensor(
                        env,
                        booleanArrayOf(step > 0),
                    )

                    val feeds = HashMap<String, OnnxTensor>(52)
                    feeds["encoder_attention_mask"] = attentionMaskTensor
                    feeds["input_ids"] = decInputTensor
                    feeds["encoder_hidden_states"] = encoderHiddenTensor
                    feeds["use_cache_branch"] = useCacheTensor

                    for (layer in 0 until NUM_DECODER_LAYERS) {
                        feeds["past_key_values.$layer.decoder.key"] = pastDecK[layer] ?: emptyKvTensor
                        feeds["past_key_values.$layer.decoder.value"] = pastDecV[layer] ?: emptyKvTensor
                        feeds["past_key_values.$layer.encoder.key"] = pastEncK[layer] ?: emptyKvTensor
                        feeds["past_key_values.$layer.encoder.value"] = pastEncV[layer] ?: emptyKvTensor
                    }

                    val stepResult = try {
                        decoderSession.run(feeds)
                    } finally {
                        decInputTensor.close()
                        useCacheTensor.close()
                    }

                    val logitsTensor = stepResult.get(0) as OnnxTensor
                    val logitsBuf = logitsTensor.floatBuffer
                    val vocabSize = logitsBuf.remaining()
                    val logits = FloatArray(vocabSize)
                    logitsBuf.get(logits)

                    for (layer in 0 until NUM_DECODER_LAYERS) {
                        val base = 1 + layer * 4
                        pastDecK[layer] = stepResult.get(base) as OnnxTensor
                        pastDecV[layer] = stepResult.get(base + 1) as OnnxTensor
                        if (step == 0) {
                            pastEncK[layer] = stepResult.get(base + 2) as OnnxTensor
                            pastEncV[layer] = stepResult.get(base + 3) as OnnxTensor
                        }
                    }

                    if (step == 0) {
                        step0Result = stepResult
                    } else {
                        prevStepResult?.close()
                        prevStepResult = stepResult
                    }

                    if (repetitionPenalty != 1.0f && generated.size > 1) {
                        val seen = HashSet<Int>(generated.size)
                        for (i in 1 until generated.size) seen.add(generated[i])
                        for (tokId in seen) {
                            if (tokId in logits.indices) {
                                if (logits[tokId] < 0f) {
                                    logits[tokId] *= repetitionPenalty
                                } else {
                                    logits[tokId] /= repetitionPenalty
                                }
                            }
                        }
                    }

                    if (noRepeatNgramSize > 0 && generated.size >= noRepeatNgramSize) {
                        val banned = getBannedNgramTokens(generated, noRepeatNgramSize)
                        for (tokId in banned) {
                            if (tokId in logits.indices) {
                                logits[tokId] = -1e9f
                            }
                        }
                    }

                    if (step < minNewTokens && EOS_TOKEN_ID in logits.indices) {
                        logits[EOS_TOKEN_ID] = -1e9f
                    }

                    var bestIdx = 0
                    var bestVal = Float.NEGATIVE_INFINITY
                    for (i in logits.indices) {
                        if (logits[i] > bestVal) {
                            bestVal = logits[i]
                            bestIdx = i
                        }
                    }

                    if (bestIdx == EOS_TOKEN_ID) break
                    generated.add(bestIdx)
                }
            } finally {
                prevStepResult?.close()
                step0Result?.close()
                emptyKvTensor.close()
            }
        } finally {
            encoderResult?.close()
            inputIdsTensor.close()
            attentionMaskTensor.close()
        }

        val outputTokens = if (generated.size > 1) generated.subList(1, generated.size) else emptyList()
        val summary = tokenizer.decode(outputTokens, skipSpecialTokens = true)
        val elapsedSec = (System.nanoTime() - startNs) / 1_000_000_000.0
        return SummaryResult(
            summary = summary,
            inputTokens = seqLen,
            outputTokens = outputTokens.size,
            elapsedSeconds = elapsedSec,
        )
    }

    private fun splitIntoChunks(text: String, chunkSize: Int, chunkOverlap: Int): List<String> {
        val sentences = SENTENCE_SPLIT_REGEX.split(text).map { it.trim() }.filter { it.isNotEmpty() }
        if (sentences.isEmpty()) return listOf(text)

        val sentLens = sentences.map { tokenizer.encode(it, addEos = false, maxLength = 100_000).size }
        val chunks = ArrayList<String>()
        var i = 0
        val n = sentences.size
        while (i < n) {
            val cur = ArrayList<String>()
            var curLen = 0
            val startI = i
            while (i < n) {
                val sLen = sentLens[i]
                if (cur.isNotEmpty() && curLen + sLen > chunkSize) break
                cur.add(sentences[i])
                curLen += sLen
                i++
            }
            chunks.add(cur.joinToString(" "))
            if (i >= n) break

            var backTokens = 0
            var backIdx = i
            while (backIdx > startI + 1 && backTokens < chunkOverlap) {
                backIdx--
                backTokens += sentLens[backIdx]
            }
            i = backIdx
        }
        return chunks
    }

    override fun close() {
        encoderSession.close()
        decoderSession.close()
    }

    companion object {
        private const val NUM_DECODER_LAYERS = 12
        private const val NUM_HEADS = 12
        private const val HEAD_DIM = 64
        private const val DECODER_START_TOKEN_ID = 0
        private const val EOS_TOKEN_ID = 1

        private val SENTENCE_SPLIT_REGEX = Regex("(?<=[.!?…\\n])\\s+")
        private val WORD_REGEX = Regex("\\p{L}+")

        private val VI_STOPWORDS = setOf(
            "và", "của", "là", "các", "có", "được", "trong", "cho", "với", "những",
            "một", "đã", "không", "tại", "từ", "về", "để", "này", "khi", "đến",
            "cũng", "như", "trên", "sau", "theo", "nhiều", "người", "sẽ", "vào",
            "ra", "lại", "nhưng", "hay", "hoặc", "nếu", "thì", "vì", "do", "bởi",
            "bị", "đang", "rất", "hơn", "nhất", "còn", "chỉ", "mới", "qua", "giữa",
            "đó", "đây", "tôi", "bạn", "chúng", "họ", "nó", "ông", "bà",
            "năm", "ngày", "tháng", "việc", "sự", "nhằm", "cùng", "rằng", "thêm",
        )

        private fun formatPrompt(text: String): String =
            if (text.lowercase().startsWith("vietnews:")) text else "vietnews: $text"

        fun computeKeywordOverlap(sourceText: String, summaryText: String): Double {
            val src = extractKeywords(sourceText)
            val sum = extractKeywords(summaryText)
            if (src.isEmpty() || sum.isEmpty()) return 0.0
            val shared = sum.count { it in src }
            return shared.toDouble() / sum.size.toDouble()
        }

        private fun extractKeywords(text: String): Set<String> {
            val norm = Normalizer.normalize(text, Normalizer.Form.NFC).lowercase()
            return WORD_REGEX.findAll(norm)
                .map { it.value }
                .filter { it.length >= 2 && it !in VI_STOPWORDS }
                .toSet()
        }

        suspend fun load(modelDir: File): ViT5Summarizer = withContext(Dispatchers.IO) {
            val tokFile = File(modelDir, "tokenizer.json")
            val encFile = File(modelDir, "encoder_model_quantized.onnx")
            val decFile = File(modelDir, "decoder_model_merged_quantized.onnx")

            val tokenizer = ViT5Tokenizer(tokFile)
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
                setInterOpNumThreads(1)
            }
            val encoderSession = env.createSession(encFile.absolutePath, opts)
            val decoderSession = env.createSession(decFile.absolutePath, opts)
            ViT5Summarizer(env, encoderSession, decoderSession, tokenizer)
        }

        private fun getBannedNgramTokens(tokens: List<Int>, n: Int): List<Int> {
            if (tokens.size < n) return emptyList()
            val prefixLen = n - 1
            val prefixStart = tokens.size - prefixLen
            val banned = ArrayList<Int>()
            val limit = tokens.size - n + 1
            for (i in 0 until limit) {
                var match = true
                for (j in 0 until prefixLen) {
                    if (tokens[i + j] != tokens[prefixStart + j]) {
                        match = false
                        break
                    }
                }
                if (match) {
                    banned.add(tokens[i + prefixLen])
                }
            }
            return banned
        }
    }
}
