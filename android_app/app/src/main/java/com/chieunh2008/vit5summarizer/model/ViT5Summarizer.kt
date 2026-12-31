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
import kotlin.coroutines.coroutineContext

data class SummaryResult(
    val summary: String,
    val inputTokens: Int,
    val outputTokens: Int,
    val elapsedSeconds: Double,
)

/**
 * Standalone ViT5 Vietnamese text summarization model powered by ONNX Runtime Android.
 * Mirrors `vit5_summarizer/model.py` 1:1 (encoder + merged KV-cache decoder).
 */
class ViT5Summarizer private constructor(
    private val env: OrtEnvironment,
    private val encoderSession: OrtSession,
    private val decoderSession: OrtSession,
    private val tokenizer: ViT5Tokenizer,
) : Closeable {

    suspend fun summarize(
        text: String,
        maxNewTokens: Int = 128,
        minNewTokens: Int = 12,
        repetitionPenalty: Float = 1.15f,
        noRepeatNgramSize: Int = 3,
        maxInputTokens: Int = 512,
    ): SummaryResult = withContext(Dispatchers.Default) {
        val cleaned = text.trim()
        if (cleaned.isEmpty()) {
            return@withContext SummaryResult("", 0, 0, 0.0)
        }

        val startNs = System.nanoTime()

        val prompt = if (cleaned.lowercase().startsWith("vietnews:")) cleaned else "vietnews: $cleaned"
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
            // 1. Run Encoder
            encoderResult = encoderSession.run(
                mapOf(
                    "input_ids" to inputIdsTensor,
                    "attention_mask" to attentionMaskTensor,
                )
            )
            val encoderHiddenTensor = encoderResult.get(0) as OnnxTensor

            // 2. Autoregressive Decoding with KV-cache
            val emptyKvShape = longArrayOf(1L, NUM_HEADS.toLong(), 0L, HEAD_DIM.toLong())
            val emptyKvTensor = OnnxTensor.createTensor(env, FloatBuffer.allocate(0), emptyKvShape)

            val pastDecK = arrayOfNulls<OnnxTensor>(NUM_DECODER_LAYERS)
            val pastDecV = arrayOfNulls<OnnxTensor>(NUM_DECODER_LAYERS)
            val pastEncK = arrayOfNulls<OnnxTensor>(NUM_DECODER_LAYERS)
            val pastEncV = arrayOfNulls<OnnxTensor>(NUM_DECODER_LAYERS)

            // Keep references to previous step's OrtSession.Result so its tensors stay alive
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

                    // Extract logits: shape [1, 1, vocab_size]
                    val logitsTensor = stepResult.get(0) as OnnxTensor
                    val logitsBuf = logitsTensor.floatBuffer
                    val vocabSize = logitsBuf.remaining()
                    val logits = FloatArray(vocabSize)
                    logitsBuf.get(logits)

                    // Update KV-cache pointers
                    for (layer in 0 until NUM_DECODER_LAYERS) {
                        val base = 1 + layer * 4
                        pastDecK[layer] = stepResult.get(base) as OnnxTensor
                        pastDecV[layer] = stepResult.get(base + 1) as OnnxTensor
                        if (step == 0) {
                            pastEncK[layer] = stepResult.get(base + 2) as OnnxTensor
                            pastEncV[layer] = stepResult.get(base + 3) as OnnxTensor
                        }
                    }

                    // Release older decoder result (keep step0Result alive for encoder KV)
                    if (step == 0) {
                        step0Result = stepResult
                    } else {
                        prevStepResult?.close()
                        prevStepResult = stepResult
                    }

                    // Repetition penalty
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

                    // No-repeat n-gram blocking
                    if (noRepeatNgramSize > 0 && generated.size >= noRepeatNgramSize) {
                        val banned = getBannedNgramTokens(generated, noRepeatNgramSize)
                        for (tokId in banned) {
                            if (tokId in logits.indices) {
                                logits[tokId] = -1e9f
                            }
                        }
                    }

                    // Minimum length enforcement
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
        SummaryResult(
            summary = summary,
            inputTokens = seqLen,
            outputTokens = outputTokens.size,
            elapsedSeconds = elapsedSec,
        )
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
