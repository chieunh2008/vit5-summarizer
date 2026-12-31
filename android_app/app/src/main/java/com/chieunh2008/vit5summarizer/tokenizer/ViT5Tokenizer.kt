package com.chieunh2008.vit5summarizer.tokenizer

import org.json.JSONObject
import java.io.File
import java.text.Normalizer

/**
 * Pure-Kotlin SentencePiece BPE tokenizer for ViT5, reading HuggingFace `tokenizer.json`.
 * Mirrors `vit5_summarizer/tokenizer.py` 1:1 with exact token ID parity.
 */
class ViT5Tokenizer(tokenizerJsonFile: File) {

    val vocab: Map<String, Int>
    val idToToken: Array<String>
    val padTokenId: Int
    val eosTokenId: Int
    val unkTokenId: Int
    private val fuseUnk: Boolean
    private val bpeRanks: Map<Pair<String, String>, Int>
    private val bpeCache = HashMap<String, List<String>>()

    init {
        val root = JSONObject(tokenizerJsonFile.readText(Charsets.UTF_8))
        val model = root.getJSONObject("model")

        val vocabJson = model.getJSONObject("vocab")
        val vocabMap = HashMap<String, Int>(vocabJson.length() * 2)
        val idArr = Array(vocabJson.length()) { "" }
        val keys = vocabJson.keys()
        while (keys.hasNext()) {
            val tok = keys.next()
            val id = vocabJson.getInt(tok)
            vocabMap[tok] = id
            if (id in idArr.indices) {
                idArr[id] = tok
            }
        }
        vocab = vocabMap
        idToToken = idArr

        padTokenId = vocab["<pad>"] ?: 0
        eosTokenId = vocab["</s>"] ?: 1
        unkTokenId = vocab["<unk>"] ?: 2
        fuseUnk = model.optBoolean("fuse_unk", true)

        val mergesJson = model.optJSONArray("merges")
        val ranks = HashMap<Pair<String, String>, Int>((mergesJson?.length() ?: 0) * 2)
        if (mergesJson != null) {
            for (i in 0 until mergesJson.length()) {
                val item = mergesJson.get(i)
                if (item is String) {
                    val idx = item.indexOf(' ')
                    if (idx > 0 && idx < item.length - 1) {
                        ranks[Pair(item.substring(0, idx), item.substring(idx + 1))] = i
                    }
                }
            }
        }
        bpeRanks = ranks
    }

    private fun normalize(text: String): String {
        val nfkc = Normalizer.normalize(text, Normalizer.Form.NFKC)
        return MULTI_SPACE_REGEX.replace(nfkc, " ").trim()
    }

    private fun preTokenize(text: String): List<String> {
        if (text.isEmpty()) return emptyList()
        val replaced = METASPACE + text.replace(' ', METASPACE)
        val pieces = ArrayList<String>()
        var start = 0
        for (i in 1 until replaced.length) {
            if (replaced[i] == METASPACE) {
                pieces.add(replaced.substring(start, i))
                start = i
            }
        }
        pieces.add(replaced.substring(start))
        return pieces
    }

    private fun bpe(piece: String): List<String> {
        bpeCache[piece]?.let { return it }
        if (piece.length <= 1) {
            val single = listOf(piece)
            bpeCache[piece] = single
            return single
        }

        var symbols = ArrayList<String>(piece.length)
        for (ch in piece) {
            symbols.add(ch.toString())
        }

        while (symbols.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestA: String? = null
            var bestB: String? = null
            for (i in 0 until symbols.size - 1) {
                val a = symbols[i]
                val b = symbols[i + 1]
                val rank = bpeRanks[Pair(a, b)]
                if (rank != null && rank < bestRank) {
                    bestRank = rank
                    bestA = a
                    bestB = b
                }
            }
            if (bestA == null || bestB == null) break

            val merged = bestA + bestB
            val next = ArrayList<String>(symbols.size)
            var i = 0
            while (i < symbols.size) {
                if (i < symbols.size - 1 && symbols[i] == bestA && symbols[i + 1] == bestB) {
                    next.add(merged)
                    i += 2
                } else {
                    next.add(symbols[i])
                    i += 1
                }
            }
            symbols = next
        }

        bpeCache[piece] = symbols
        return symbols
    }

    fun encode(text: String, addEos: Boolean = true, maxLength: Int = 1024): LongArray {
        val normalized = normalize(text)
        val ids = ArrayList<Int>()
        for (piece in preTokenize(normalized)) {
            for (tok in bpe(piece)) {
                val tid = vocab[tok]
                if (tid == null) {
                    if (!(fuseUnk && ids.isNotEmpty() && ids.last() == unkTokenId)) {
                        ids.add(unkTokenId)
                    }
                } else {
                    ids.add(tid)
                }
            }
        }

        val finalList = if (addEos) {
            val truncated = if (ids.size >= maxLength) ids.subList(0, maxLength - 1) else ids
            ArrayList(truncated).apply { add(eosTokenId) }
        } else {
            if (ids.size > maxLength) ids.subList(0, maxLength) else ids
        }

        return LongArray(finalList.size) { finalList[it].toLong() }
    }

    fun decode(ids: List<Int>, skipSpecialTokens: Boolean = true): String {
        val sb = StringBuilder()
        for (tid in ids) {
            if (skipSpecialTokens && (tid == padTokenId || tid == eosTokenId || tid == unkTokenId)) {
                continue
            }
            if (tid in idToToken.indices) {
                sb.append(idToToken[tid])
            }
        }
        var text = Normalizer.normalize(sb.toString().replace(METASPACE, ' '), Normalizer.Form.NFC)
        text = MULTI_SPACE_REGEX.replace(text, " ").trim()
        text = PUNCT_BEFORE_REGEX.replace(text, "$1")
        text = PUNCT_AFTER_REGEX.replace(text, "$1")
        return text
    }

    companion object {
        private const val METASPACE = '\u2581'
        private val MULTI_SPACE_REGEX = Regex("\\s+")
        private val PUNCT_BEFORE_REGEX = Regex("\\s+([.,;:!?%)\\]])")
        private val PUNCT_AFTER_REGEX = Regex("([(\\[])\\s+")
    }
}
