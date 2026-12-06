package ai.subvocal.app

import android.util.Log
import org.json.JSONObject
import java.io.File
import kotlin.math.ceil
import kotlin.math.min

/**
 * The metadata of the model, from model.json next to whisper.bin. subvocal/eval_ggml.py writes the
 * file, and deploy.sh pushes it. A model without the file uses the full window for the final text.
 */
data class ModelInfo(
    val run: String,
    /** True if the final transcript uses the short window. */
    val finalShort: Boolean,
    /** The rule of subvocal/short_window.py, or null if the model was not trained for it. */
    val window: ShortWindow?,
) {
    companion object {
        val NONE = ModelInfo(run = "", finalShort = false, window = null)

        fun read(modelFile: File): ModelInfo {
            val f = File(modelFile.parentFile, "model.json")
            if (!f.isFile) return NONE
            return try {
                val j = JSONObject(f.readText())
                val w = j.optJSONObject("short_window")?.let {
                    ShortWindow(
                        samplesPerPosition = it.getInt("samples_per_position"),
                        margin = it.getInt("margin"),
                        bucket = it.getInt("bucket"),
                        max = it.getInt("max"),
                    )
                }
                ModelInfo(
                    run = j.optString("run"),
                    finalShort = j.optString("final_window") == "short" && w != null,
                    window = w,
                )
            } catch (e: Exception) {
                Log.w("Subvocal", "cannot read $f: $e")
                NONE
            }
        }
    }
}

/**
 * The short encoder window. The same formula as audio_ctx() in subvocal/short_window.py:
 * min(max, round_up(ceil(n_samples / samples_per_position) + margin, bucket)).
 */
data class ShortWindow(val samplesPerPosition: Int, val margin: Int, val bucket: Int, val max: Int) {
    fun audioCtx(nSamples: Int): Int {
        val n = ceil(nSamples / samplesPerPosition.toDouble()).toInt() + margin
        return min(max, ceil(n / bucket.toDouble()).toInt() * bucket)
    }
}
