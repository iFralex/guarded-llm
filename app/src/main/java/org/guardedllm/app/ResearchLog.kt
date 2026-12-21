package org.guardedllm.app

import android.content.Context
import android.content.pm.ApplicationInfo
import kotlinx.coroutines.flow.MutableStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Debug-only research log for the capture experiments. Off by default and unavailable in release
 * builds. When switched on it stores, in the app's private storage, each text the classifier
 * received and its score, so captured text can be compared with the scripted reference
 * conversation. Use it only with test accounts and invented messages; clear it after pulling.
 * Pull with: adb shell run-as org.guardedllm.app cat files/research-capture.jsonl
 */
object ResearchLog {
    val enabled = MutableStateFlow(false)
    val entries = MutableStateFlow(0)

    fun available(context: Context): Boolean =
        (context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0

    private fun file(context: Context) = File(context.filesDir, "research-capture.jsonl")

    @Synchronized fun record(context: Context, source: String, text: String, direction: Direction?, result: Classification) {
        if (!enabled.value || !available(context)) return
        val line = JSONObject()
            .put("time_ms", System.currentTimeMillis())
            .put("source", source)
            .put("text", text)
            .put("direction", direction?.name ?: JSONObject.NULL)
            .put("toxic", (result.scores["toxic"] ?: 0f).toDouble())
            .put("flagged", result.flagged)
            .put("inference_ms", result.elapsedMs)
        // A logging failure must never affect monitoring or show up as a model error.
        if (append(context, line)) entries.value = entries.value + 1
    }

    private var lastScreen: List<ScreenPhrase>? = null

    /**
     * AWARE-Light baseline: one entry per changed screen, like the original sensor (unchanged screens are skipped).
     * Returns true only when a record was actually written.
     */
    @Synchronized fun recordScreen(context: Context, phrases: List<ScreenPhrase>): Boolean {
        if (!enabled.value || !available(context) || phrases.isEmpty() || phrases == lastScreen) return false
        lastScreen = phrases
        val array = JSONArray()
        phrases.forEach { array.put(JSONObject().put("text", it.text).put("left", it.left).put("right", it.right)) }
        val line = JSONObject().put("time_ms", System.currentTimeMillis()).put("source", "screen")
            .put("screen_width", context.resources.displayMetrics.widthPixels).put("phrases", array)
        return append(context, line)
    }

    private fun append(context: Context, line: JSONObject): Boolean =
        try { file(context).appendText(line.toString() + "\n"); true } catch (_: Exception) { false }

    @Synchronized fun clear(context: Context) {
        file(context).delete()
        entries.value = 0
        lastScreen = null
    }
}
