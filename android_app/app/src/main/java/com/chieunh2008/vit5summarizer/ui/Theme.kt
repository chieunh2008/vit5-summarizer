package com.chieunh2008.vit5summarizer.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

object AppColors {
    val Background = Color(0xFFF8FAFC)
    val Surface = Color(0xFFFFFFFF)
    val Border = Color(0xFFE2E8F0)
    val Primary = Color(0xFF1D4ED8)
    val PrimaryHover = Color(0xFF1E40AF)
    val PrimarySoft = Color(0xFFEFF6FF)
    val TextPrimary = Color(0xFF0F172A)
    val TextSecondary = Color(0xFF475569)

    val ReadyText = Color(0xFF15803D)
    val ReadyBg = Color(0xFFDCFCE7)
    val LoadingText = Color(0xFFB45309)
    val LoadingBg = Color(0xFFFEF3C7)
    val ErrorText = Color(0xFFB91C1C)
    val ErrorBg = Color(0xFFFEE2E2)
}

private val LightColors = lightColorScheme(
    primary = AppColors.Primary,
    onPrimary = Color.White,
    secondary = AppColors.PrimaryHover,
    background = AppColors.Background,
    surface = AppColors.Surface,
    onBackground = AppColors.TextPrimary,
    onSurface = AppColors.TextPrimary,
    outline = AppColors.Border,
)

@Composable
fun ViT5Theme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = LightColors,
        content = content,
    )
}
