package ai.subvocal.app

import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * A local log of each correction, in the private storage of the app (corrections.jsonl).
 * Each line is one JSON object: the time, T1, T2, T2p, the selected text, and the scores.
 * Since v4, the file also has one line for each LLM correction (see appendLlm).
 * The log has only text, no audio. It is data for a future correction step with an LLM.
 *
 * To copy the log to the laptop:
 *   adb shell run-as ai.subvocal.app cat files/corrections.jsonl > corrections.jsonl
 */
class CorrectionLog(private val file: File) {
    fun append(
        t1: String, t2: String, t2p: String,
        selected: Correction.Scored?, scored: List<Correction.Scored>,
        audio1Seconds: Double, audio2Seconds: Double, timesMs: Map<String, Long>,
    ) {
        try {
            val j = JSONObject()
            j.put("time", SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssZ", Locale.US).format(Date()))
            j.put("t1", t1)
            j.put("t2", t2)
            j.put("t2p", t2p)
            j.put("selected", selected?.candidate?.text ?: "")
            j.put("source", selected?.candidate?.source?.label ?: "")
            j.put("audio1_s", audio1Seconds)
            j.put("audio2_s", audio2Seconds)
            val cands = JSONArray()
            for (s in scored) {
                val c = JSONObject()
                c.put("source", s.candidate.source.label)
                c.put("text", s.candidate.text)
                // One item for each recording: [sum of the log probabilities, tokens], or null.
                val per = JSONArray()
                for (x in s.scores) per.put(if (x == null) JSONObject.NULL else JSONArray(listOf(x.logProb, x.tokens)))
                c.put("scores", per)
                c.put("mean", s.value ?: JSONObject.NULL)
                cands.put(c)
            }
            j.put("candidates", cands)
            j.put("ms", JSONObject(timesMs as Map<*, *>))
            file.appendText(j.toString() + "\n", Charsets.UTF_8)
        } catch (e: Exception) {
            Log.w("Subvocal", "cannot write the correction log: $e")
        }
    }

    /**
     * One LLM correction (v4) in the same file. The line has "kind": "llm". A line without
     * "kind" is a two-recording correction (above).
     * [output] is the raw answer of the model (null if the run failed or stopped). [used] is the
     * text that the app showed and spoke. [result] is the reason: changed, same, failed, timeout, ...
     */
    fun appendLlm(
        raw: String, output: String?, used: String, result: String, context: List<String>,
        totalMs: Long, promptTokens: Long, generatedTokens: Long,
    ) {
        try {
            val j = JSONObject()
            j.put("time", SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssZ", Locale.US).format(Date()))
            j.put("kind", "llm")
            j.put("raw", raw)
            j.put("output", output ?: JSONObject.NULL)
            j.put("used", used)
            j.put("result", result)
            j.put("context", JSONArray(context))
            j.put("ms", totalMs)
            j.put("prompt_tokens", promptTokens)
            j.put("generated_tokens", generatedTokens)
            file.appendText(j.toString() + "\n", Charsets.UTF_8)
        } catch (e: Exception) {
            Log.w("Subvocal", "cannot write the correction log: $e")
        }
    }
}
