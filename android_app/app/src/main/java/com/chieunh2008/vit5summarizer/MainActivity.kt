package com.chieunh2008.vit5summarizer

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.chieunh2008.vit5summarizer.ui.SummarizerScreen
import com.chieunh2008.vit5summarizer.ui.ViT5Theme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            ViT5Theme {
                SummarizerScreen()
            }
        }
    }
}
