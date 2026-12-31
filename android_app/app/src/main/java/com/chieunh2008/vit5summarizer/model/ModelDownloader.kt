package com.chieunh2008.vit5summarizer.model

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import kotlin.coroutines.coroutineContext

data class DownloadProgress(
    val fileName: String,
    val downloadedBytes: Long,
    val totalBytes: Long,
    val fileIndex: Int,
    val totalFiles: Int,
)

object ModelDownloader {
    const val RELEASE_BASE_URL =
        "https://github.com/chieunh2008/vit5-summarizer/releases/download/v1.0.0"

    val REQUIRED_FILES = listOf(
        "tokenizer.json",
        "encoder_model_quantized.onnx",
        "decoder_model_merged_quantized.onnx",
    )

    fun getModelDir(context: Context): File =
        File(context.filesDir, "vit5_models").apply { mkdirs() }

    fun getMissingFiles(modelDir: File): List<String> =
        REQUIRED_FILES.filter { fname ->
            val f = File(modelDir, fname)
            !f.isFile || f.length() == 0L
        }

    fun isModelReady(context: Context): Boolean =
        getMissingFiles(getModelDir(context)).isEmpty()

    suspend fun ensureModelFiles(
        context: Context,
        baseUrl: String = RELEASE_BASE_URL,
        onProgress: (DownloadProgress) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        val modelDir = getModelDir(context)
        val missing = getMissingFiles(modelDir)
        if (missing.isEmpty()) return@withContext modelDir

        val totalFiles = missing.size
        missing.forEachIndexed { idx, fname ->
            coroutineContext.ensureActive()
            val url = "${baseUrl.trimEnd('/')}/$fname"
            val dest = File(modelDir, fname)
            val tmp = File(modelDir, "$fname.part")

            var conn: HttpURLConnection? = null
            try {
                conn = openFollowingRedirects(url)
                val totalBytes = conn.contentLengthLong.coerceAtLeast(0L)
                var downloaded = 0L
                val buffer = ByteArray(256 * 1024)

                conn.inputStream.use { input ->
                    FileOutputStream(tmp).use { output ->
                        while (true) {
                            coroutineContext.ensureActive()
                            val read = input.read(buffer)
                            if (read == -1) break
                            output.write(buffer, 0, read)
                            downloaded += read
                            onProgress(
                                DownloadProgress(
                                    fileName = fname,
                                    downloadedBytes = downloaded,
                                    totalBytes = totalBytes,
                                    fileIndex = idx + 1,
                                    totalFiles = totalFiles,
                                )
                            )
                        }
                    }
                }
                if (dest.exists()) dest.delete()
                if (!tmp.renameTo(dest)) {
                    tmp.copyTo(dest, overwrite = true)
                    tmp.delete()
                }
            } catch (e: Exception) {
                if (tmp.exists()) tmp.delete()
                throw e
            } finally {
                conn?.disconnect()
            }
        }
        modelDir
    }

    private fun openFollowingRedirects(startUrl: String): HttpURLConnection {
        var currentUrl = startUrl
        repeat(6) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = true
                connectTimeout = 30_000
                readTimeout = 60_000
                setRequestProperty("User-Agent", "ViT5Summarizer-Android/1.0")
            }
            val code = conn.responseCode
            if (code in 300..399) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) {
                    throw IllegalStateException("Redirect without Location header for $currentUrl")
                }
                currentUrl = loc
            } else if (code in 200..299) {
                return conn
            } else {
                conn.disconnect()
                throw IllegalStateException("HTTP $code while downloading $currentUrl")
            }
        }
        throw IllegalStateException("Too many redirects for $startUrl")
    }
}
