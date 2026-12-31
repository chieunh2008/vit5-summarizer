package com.chieunh2008.vit5summarizer.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.ContentPaste
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.Download
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.chieunh2008.vit5summarizer.model.DownloadProgress
import com.chieunh2008.vit5summarizer.model.ModelDownloader
import com.chieunh2008.vit5summarizer.model.SummaryResult
import com.chieunh2008.vit5summarizer.model.ViT5Summarizer
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.util.Locale

data class SampleArticle(val label: String, val text: String)

val SAMPLE_ARTICLES = listOf(
    SampleArticle(
        label = "Mẫu 1: Công nghệ AI",
        text = "VietAI là tổ chức phi lợi nhuận với sứ mệnh ươm mầm tài năng về trí tuệ nhân tạo và xây dựng một cộng đồng các chuyên gia trong lĩnh vực trí tuệ nhân tạo đẳng cấp quốc tế tại Việt Nam. Tổ chức đã đào tạo hàng nghìn kỹ sư AI và công bố nhiều công trình nghiên cứu có giá trị, trong đó có mô hình ngôn ngữ tiếng Việt ViT5 đạt kết quả vượt trội trên các bài toán tóm tắt văn bản và nhận dạng thực thể."
    ),
    SampleArticle(
        label = "Mẫu 2: Kinh tế",
        text = "Theo báo cáo mới nhất từ Tổng cục Thống kê, kim ngạch xuất khẩu hàng hóa của Việt Nam trong quý III tiếp tục tăng trưởng tích cực nhờ sự phục hồi mạnh mẽ của nhóm hàng điện tử, máy tính, linh kiện và nông sản chủ lực. Các chuyên gia kinh tế nhận định nếu duy trì đà cải cách thủ tục hành chính và tận dụng tốt các hiệp định thương mại tự do thế hệ mới, xuất khẩu cả năm có thể vượt mục tiêu đề ra."
    ),
    SampleArticle(
        label = "Mẫu 3: Khoa học",
        text = "Các nhà khoa học vừa công bố kết quả nghiên cứu về một loại vật liệu pin thể rắn mới có mật độ năng lượng cao gấp rưỡi so với pin lithium-ion truyền thống và giảm đáng kể nguy cơ cháy nổ. Công nghệ này cho phép xe điện di chuyển quãng đường dài hơn sau mỗi lần sạc đầy, đồng thời rút ngắn thời gian sạc xuống dưới 15 phút trong điều kiện thử nghiệm."
    ),
)

enum class LengthPreset(val label: String, val maxTokens: Int) {
    SHORT("Ngắn (128)", 128),
    MEDIUM("Vừa (256)", 256),
    LONG("Dài (384)", 384),
}

private enum class ModelState {
    NOT_DOWNLOADED,
    DOWNLOADING,
    LOADING,
    READY,
    SUMMARIZING,
    ERROR,
}

@Composable
fun SummarizerScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var inputText by remember { mutableStateOf("") }
    var outputText by remember { mutableStateOf("") }
    var lastResult by remember { mutableStateOf<SummaryResult?>(null) }
    var selectedPreset by remember { mutableStateOf(LengthPreset.MEDIUM) }
    var modelState by remember {
        mutableStateOf(
            if (ModelDownloader.isModelReady(context)) ModelState.LOADING else ModelState.NOT_DOWNLOADED
        )
    }
    var statusMessage by remember { mutableStateOf("") }
    var errorMessage by remember { mutableStateOf<String?>(null) }
    var downloadProgress by remember { mutableStateOf<DownloadProgress?>(null) }
    var copiedNotice by remember { mutableStateOf(false) }

    var summarizer by remember { mutableStateOf<ViT5Summarizer?>(null) }
    var activeJob by remember { mutableStateOf<Job?>(null) }

    fun loadModelIfReady() {
        activeJob?.cancel()
        activeJob = scope.launch {
            try {
                errorMessage = null
                modelState = ModelState.LOADING
                statusMessage = "Đang nạp model ViT5 ONNX..."
                val dir = ModelDownloader.getModelDir(context)
                val engine = ViT5Summarizer.load(dir)
                summarizer?.close()
                summarizer = engine
                modelState = ModelState.READY
                statusMessage = "Sẵn sàng (Offline)"
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                modelState = ModelState.ERROR
                errorMessage = "Không thể nạp model: ${e.message}"
            }
        }
    }

    fun startDownloadAndLoad() {
        activeJob?.cancel()
        activeJob = scope.launch {
            try {
                errorMessage = null
                modelState = ModelState.DOWNLOADING
                statusMessage = "Đang tải model ONNX INT8..."
                val dir = ModelDownloader.ensureModelFiles(context) { prog ->
                    downloadProgress = prog
                }
                downloadProgress = null
                modelState = ModelState.LOADING
                statusMessage = "Đang nạp model ViT5 ONNX..."
                val engine = ViT5Summarizer.load(dir)
                summarizer?.close()
                summarizer = engine
                modelState = ModelState.READY
                statusMessage = "Sẵn sàng (Offline)"
            } catch (e: CancellationException) {
                downloadProgress = null
                modelState = if (ModelDownloader.isModelReady(context)) {
                    ModelState.LOADING
                } else {
                    ModelState.NOT_DOWNLOADED
                }
                statusMessage = "Đã hủy tải model"
            } catch (e: Exception) {
                downloadProgress = null
                modelState = ModelState.ERROR
                errorMessage = "Lỗi tải model: ${e.message}"
            }
        }
    }

    LaunchedEffect(Unit) {
        if (ModelDownloader.isModelReady(context)) {
            loadModelIfReady()
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            activeJob?.cancel()
            summarizer?.close()
        }
    }

    val inputWords = remember(inputText) { countWords(inputText) }
    val outputWords = remember(outputText) { countWords(outputText) }

    Surface(
        modifier = Modifier.fillMaxSize(),
        color = AppColors.Background,
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            // 1. Header Bar
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "ViT5 Summarizer",
                        fontSize = 22.sp,
                        fontWeight = FontWeight.Bold,
                        color = AppColors.TextPrimary,
                    )
                    Text(
                        text = "Tóm tắt văn bản tiếng Việt • Offline ONNX",
                        fontSize = 13.sp,
                        color = AppColors.TextSecondary,
                    )
                }
                StatusPill(modelState = modelState)
            }

            // 2. Model Download / Status Card
            if (modelState == ModelState.NOT_DOWNLOADED ||
                modelState == ModelState.DOWNLOADING ||
                modelState == ModelState.LOADING ||
                modelState == ModelState.ERROR
            ) {
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(12.dp),
                    colors = CardDefaults.cardColors(containerColor = AppColors.Surface),
                    border = BorderStroke(1.dp, AppColors.Border),
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        when (modelState) {
                            ModelState.NOT_DOWNLOADED -> {
                                Text(
                                    text = "Cần tải model ViT5 ONNX INT8 (~430 MB) ở lần chạy đầu tiên để sử dụng hoàn toàn offline.",
                                    fontSize = 13.sp,
                                    color = AppColors.TextSecondary,
                                )
                                Button(
                                    onClick = { startDownloadAndLoad() },
                                    colors = ButtonDefaults.buttonColors(containerColor = AppColors.Primary),
                                    shape = RoundedCornerShape(8.dp),
                                ) {
                                    Icon(Icons.Default.Download, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(8.dp))
                                    Text("Tải model ngay")
                                }
                            }
                            ModelState.DOWNLOADING -> {
                                val prog = downloadProgress
                                val label = if (prog != null && prog.totalBytes > 0) {
                                    val doneMb = prog.downloadedBytes / (1024.0 * 1024.0)
                                    val totalMb = prog.totalBytes / (1024.0 * 1024.0)
                                    String.format(
                                        Locale.US,
                                        "Đang tải (%d/%d): %s — %.1f / %.1f MB",
                                        prog.fileIndex, prog.totalFiles, prog.fileName, doneMb, totalMb
                                    )
                                } else {
                                    "Đang kết nối tới GitHub Releases..."
                                }
                                Text(text = label, fontSize = 13.sp, color = AppColors.TextPrimary)
                                if (prog != null && prog.totalBytes > 0) {
                                    LinearProgressIndicator(
                                        progress = { (prog.downloadedBytes.toFloat() / prog.totalBytes.toFloat()).coerceIn(0f, 1f) },
                                        modifier = Modifier.fillMaxWidth().height(8.dp).clip(RoundedCornerShape(4.dp)),
                                        color = AppColors.Primary,
                                    )
                                } else {
                                    LinearProgressIndicator(
                                        modifier = Modifier.fillMaxWidth().height(8.dp).clip(RoundedCornerShape(4.dp)),
                                        color = AppColors.Primary,
                                    )
                                }
                                OutlinedButton(
                                    onClick = { activeJob?.cancel() },
                                    shape = RoundedCornerShape(8.dp),
                                ) {
                                    Text("Hủy tải")
                                }
                            }
                            ModelState.LOADING -> {
                                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                    CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp, color = AppColors.Primary)
                                    Text(text = statusMessage, fontSize = 13.sp, color = AppColors.TextPrimary)
                                }
                            }
                            ModelState.ERROR -> {
                                Text(
                                    text = errorMessage ?: "Đã xảy ra lỗi không xác định.",
                                    fontSize = 13.sp,
                                    color = AppColors.ErrorText,
                                )
                                Button(
                                    onClick = { startDownloadAndLoad() },
                                    colors = ButtonDefaults.buttonColors(containerColor = AppColors.Primary),
                                    shape = RoundedCornerShape(8.dp),
                                ) {
                                    Text("Thử lại")
                                }
                            }
                            else -> Unit
                        }
                    }
                }
            }

            // 3. Input Card
            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(12.dp),
                colors = CardDefaults.cardColors(containerColor = AppColors.Surface),
                border = BorderStroke(1.dp, AppColors.Border),
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "Văn bản gốc",
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = AppColors.TextPrimary,
                        )
                        Text(
                            text = "$inputWords từ • ${inputText.length} ký tự",
                            fontSize = 12.sp,
                            color = AppColors.TextSecondary,
                        )
                    }

                    // Sample Chips
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        SAMPLE_ARTICLES.forEach { sample ->
                            AssistChip(
                                onClick = {
                                    inputText = sample.text
                                    copiedNotice = false
                                },
                                label = { Text(sample.label, fontSize = 12.sp) },
                                colors = AssistChipDefaults.assistChipColors(
                                    containerColor = AppColors.PrimarySoft,
                                    labelColor = AppColors.Primary,
                                ),
                                border = BorderStroke(1.dp, AppColors.Primary.copy(alpha = 0.25f)),
                            )
                        }
                    }

                    OutlinedTextField(
                        value = inputText,
                        onValueChange = { inputText = it },
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 160.dp, max = 260.dp),
                        placeholder = {
                            Text(
                                "Nhập hoặc dán đoạn văn bản tiếng Việt cần tóm tắt...",
                                color = AppColors.TextSecondary.copy(alpha = 0.7f),
                            )
                        },
                        shape = RoundedCornerShape(8.dp),
                    )

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        OutlinedButton(
                            onClick = {
                                val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                val pasted = cm.primaryClip?.getItemAt(0)?.coerceToText(context)?.toString()
                                if (!pasted.isNullOrBlank()) {
                                    inputText = pasted
                                }
                            },
                            shape = RoundedCornerShape(8.dp),
                        ) {
                            Icon(Icons.Default.ContentPaste, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Dán", fontSize = 13.sp)
                        }
                        OutlinedButton(
                            onClick = {
                                inputText = ""
                                outputText = ""
                                lastResult = null
                                copiedNotice = false
                            },
                            shape = RoundedCornerShape(8.dp),
                        ) {
                            Icon(Icons.Default.DeleteOutline, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Xóa", fontSize = 13.sp)
                        }
                    }
                }
            }

            // 4. Length Preset & Summarize Button
            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(12.dp),
                colors = CardDefaults.cardColors(containerColor = AppColors.Surface),
                border = BorderStroke(1.dp, AppColors.Border),
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        text = "Độ dài tóm tắt tối đa",
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                        color = AppColors.TextSecondary,
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        LengthPreset.entries.forEach { preset ->
                            val selected = preset == selectedPreset
                            FilterChip(
                                selected = selected,
                                onClick = { selectedPreset = preset },
                                label = { Text(preset.label, fontSize = 13.sp) },
                                modifier = Modifier.weight(1f),
                                colors = FilterChipDefaults.filterChipColors(
                                    selectedContainerColor = AppColors.PrimarySoft,
                                    selectedLabelColor = AppColors.Primary,
                                ),
                            )
                        }
                    }

                    Button(
                        onClick = {
                            val engine = summarizer ?: return@Button
                            val textToSummarize = inputText.trim()
                            if (textToSummarize.isEmpty()) return@Button
                            activeJob?.cancel()
                            activeJob = scope.launch {
                                try {
                                    errorMessage = null
                                    copiedNotice = false
                                    modelState = ModelState.SUMMARIZING
                                    val res = engine.summarize(
                                        text = textToSummarize,
                                        maxNewTokens = selectedPreset.maxTokens,
                                    )
                                    outputText = res.summary
                                    lastResult = res
                                    modelState = ModelState.READY
                                } catch (e: CancellationException) {
                                    modelState = ModelState.READY
                                } catch (e: Exception) {
                                    modelState = ModelState.ERROR
                                    errorMessage = "Lỗi khi tóm tắt: ${e.message}"
                                }
                            }
                        },
                        enabled = modelState == ModelState.READY && inputText.isNotBlank(),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(48.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = AppColors.Primary),
                        shape = RoundedCornerShape(10.dp),
                    ) {
                        if (modelState == ModelState.SUMMARIZING) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(18.dp),
                                color = Color.White,
                                strokeWidth = 2.dp,
                            )
                            Spacer(Modifier.width(10.dp))
                            Text("Đang tóm tắt...", fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                        } else {
                            Icon(Icons.Default.AutoAwesome, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Tóm tắt văn bản", fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
            }

            // 5. Output Card
            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(12.dp),
                colors = CardDefaults.cardColors(containerColor = AppColors.Surface),
                border = BorderStroke(1.dp, AppColors.Border),
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "Kết quả tóm tắt",
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = AppColors.TextPrimary,
                        )
                        val res = lastResult
                        if (res != null && outputText.isNotBlank()) {
                            val ratio = if (inputWords > 0) {
                                ((1.0 - outputWords.toDouble() / inputWords.toDouble()) * 100.0)
                                    .coerceIn(0.0, 99.0)
                            } else 0.0
                            val chunkInfo = if (res.chunksProcessed > 1) " • ${res.chunksProcessed} đoạn" else ""
                            Text(
                                text = String.format(
                                    Locale.US,
                                    "%d từ • Rút gọn %.0f%%%s • %.2fs",
                                    outputWords, ratio, chunkInfo, res.elapsedSeconds
                                ),
                                fontSize = 12.sp,
                                color = AppColors.Primary,
                                fontWeight = FontWeight.Medium,
                            )
                        }
                    }

                    val warn = lastResult?.warning
                    if (!warn.isNullOrBlank()) {
                        Text(
                            text = warn,
                            fontSize = 12.sp,
                            color = AppColors.LoadingText,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(8.dp))
                                .background(AppColors.LoadingBg)
                                .padding(horizontal = 10.dp, vertical = 6.dp),
                        )
                    }

                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 120.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(AppColors.Background)
                            .padding(12.dp),
                    ) {
                        Text(
                            text = if (outputText.isNotBlank()) outputText else "Bản tóm tắt sẽ hiển thị tại đây.",
                            fontSize = 15.sp,
                            lineHeight = 22.sp,
                            color = if (outputText.isNotBlank()) AppColors.TextPrimary else AppColors.TextSecondary.copy(alpha = 0.7f),
                        )
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        OutlinedButton(
                            onClick = {
                                val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                cm.setPrimaryClip(ClipData.newPlainText("ViT5 Summary", outputText))
                                copiedNotice = true
                            },
                            enabled = outputText.isNotBlank(),
                            shape = RoundedCornerShape(8.dp),
                        ) {
                            Icon(Icons.Default.ContentCopy, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(if (copiedNotice) "Đã sao chép!" else "Sao chép kết quả", fontSize = 13.sp)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun StatusPill(modelState: ModelState) {
    val (label, bg, fg) = when (modelState) {
        ModelState.READY -> Triple("Sẵn sàng", AppColors.ReadyBg, AppColors.ReadyText)
        ModelState.NOT_DOWNLOADED -> Triple("Chưa tải model", AppColors.LoadingBg, AppColors.LoadingText)
        ModelState.DOWNLOADING -> Triple("Đang tải...", AppColors.LoadingBg, AppColors.LoadingText)
        ModelState.LOADING -> Triple("Đang nạp...", AppColors.LoadingBg, AppColors.LoadingText)
        ModelState.SUMMARIZING -> Triple("Đang tóm tắt...", AppColors.PrimarySoft, AppColors.Primary)
        ModelState.ERROR -> Triple("Lỗi", AppColors.ErrorBg, AppColors.ErrorText)
    }
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(999.dp))
            .background(bg)
            .padding(horizontal = 10.dp, vertical = 5.dp),
    ) {
        Text(
            text = label,
            fontSize = 12.sp,
            fontWeight = FontWeight.SemiBold,
            color = fg,
        )
    }
}

private fun countWords(text: String): Int {
    val trimmed = text.trim()
    if (trimmed.isEmpty()) return 0
    return trimmed.split(Regex("\\s+")).size
}
