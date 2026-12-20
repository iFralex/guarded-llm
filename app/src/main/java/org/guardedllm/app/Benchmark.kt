package org.guardedllm.app

import android.content.Context
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import org.json.JSONObject
import kotlin.concurrent.thread

/**
 * Debug-only on-device benchmark, started from adb:
 *   adb shell am start -S -W -n org.guardedllm.app/.MainActivity --ei benchmark_runs 50
 * Results are written to logcat under the tag GLBENCH as one JSON object per line
 * (read them with: adb logcat -d -s GLBENCH). Uses fixed invented sentences only.
 */
object Benchmark {
    const val TAG = "GLBENCH"
    @Volatile private var running = false

    private val inputs = linkedMapOf(
        "short" to "You are horrible and nobody likes you.",
        "medium" to "Hey, are we still meeting after class today? I need to give you back your notes before the exam, and maybe we can grab something to eat after.",
        "long" to List(6) {
            "Message ${it + 1}: I don't understand why you keep posting those pictures of me in the group chat after I asked you to stop yesterday."
        }.joinToString(" "),
    )

    fun start(context: Context, runs: Int) {
        if (running || runs <= 0 || !ResearchLog.available(context)) return
        running = true
        val app = context.applicationContext
        thread(name = "guarded-llm-benchmark") {
            try { run(app, runs) } catch (e: Exception) {
                Log.e(TAG, JSONObject().put("event", "error").put("message", e.toString()).toString())
            } finally { running = false }
        }
    }

    private fun memory(): JSONObject = JSONObject()
        .put("pss_kb", Debug.getPss())
        .put("native_heap_kb", Debug.getNativeHeapAllocatedSize() / 1024)
        .put("java_heap_kb", (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) / 1024)

    private fun run(context: Context, runs: Int) {
        Log.i(TAG, JSONObject().put("event", "start").put("runs", runs).put("memory_before", memory()).toString())
        val loadStart = SystemClock.elapsedRealtimeNanos()
        val classifier = OnnxToxicityClassifier(context)
        val loadMs = (SystemClock.elapsedRealtimeNanos() - loadStart) / 1e6
        Log.i(TAG, JSONObject().put("event", "load").put("load_ms", loadMs)
            .put("model_copied", classifier.modelCopied).put("model_bytes", classifier.modelBytes)
            .put("memory_after_load", memory()).toString())
        classifier.use { model ->
            repeat(3) { model.classify(inputs.getValue("medium")) }  // warm-up, not reported
            for ((name, text) in inputs) {
                val times = DoubleArray(runs)
                var score = 0f
                for (i in 0 until runs) {
                    val t = SystemClock.elapsedRealtimeNanos()
                    score = model.classify(text).scores["toxic"] ?: 0f
                    times[i] = (SystemClock.elapsedRealtimeNanos() - t) / 1e6
                }
                times.sort()
                Log.i(TAG, JSONObject().put("event", "latency").put("input", name).put("characters", text.length)
                    .put("runs", runs).put("toxic", score.toDouble())
                    .put("median_ms", times[runs / 2]).put("p90_ms", times[(runs * 9 / 10).coerceAtMost(runs - 1)])
                    .put("min_ms", times.first()).put("max_ms", times.last()).put("mean_ms", times.average()).toString())
            }
            Log.i(TAG, JSONObject().put("event", "done").put("memory_after_runs", memory()).toString())
        }
    }
}
