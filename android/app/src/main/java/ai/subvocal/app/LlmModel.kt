package ai.subvocal.app

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.Executors

private const val TAG = "Subvocal"

/**
 * The on-device LLM (llama.cpp) for the correction of the final transcript.
 * All calls use one thread, because a llama context cannot do two runs at the same time.
 */
class LlmModel private constructor(private val handle: Long, val file: File, val threads: Int) {
    private val executor = Executors.newSingleThreadExecutor()
    private val dispatcher = executor.asCoroutineDispatcher()

    /** The data of one correction run, for the screen and the log. */
    data class Run(
        /** The raw answer of the model, or null if the run failed or stopped. */
        val output: String?,
        val inputTokens: Int,
        val maxTokens: Int,
        val promptTokens: Long,
        val newPromptTokens: Long,
        val generatedTokens: Long,
        val promptMs: Long,
        val generateMs: Long,
        /** The time from the call to the result, with the wait for the thread. */
        val totalMs: Long,
        val timedOut: Boolean,
    )

    /** abort() increments it. A run that starts after a stop request does not start. */
    private var epoch = 0
    private val lock = Any()

    /** Stop the run that is in progress or that waits (for example when the user records again). */
    fun abort() = synchronized(lock) {
        epoch++
        LlmLib.nativeSetAbort(handle, true)
    }

    /**
     * Correct the transcript with the context of the earlier sentences. When [timeoutMs] ends,
     * the run stops, and the output is null.
     */
    suspend fun correct(text: String, context: List<String>, timeoutMs: Long): Run {
        val t0 = System.nanoTime()
        val start = synchronized(lock) { epoch }
        val (run, late) = LlmCorrection.withDeadline(timeoutMs, ::abort) {
            withContext(dispatcher) {
                // Clear the stop flag of an old run, but not a stop request for this run.
                val stopped = synchronized(lock) {
                    (epoch != start).also { if (!it) LlmLib.nativeSetAbort(handle, false) }
                }
                if (stopped) return@withContext Run(null, 0, 0, 0, 0, 0, 0, 0, 0, false)
                val inputTokens = LlmLib.nativeCountTokens(handle, text.toByteArray(Charsets.UTF_8))
                val maxTokens = LlmCorrection.maxTokens(inputTokens)
                val out = LlmLib.nativeGenerate(
                    handle,
                    LlmCorrection.prefix().toByteArray(Charsets.UTF_8),
                    LlmCorrection.suffix(text, context).toByteArray(Charsets.UTF_8),
                    maxTokens,
                )?.toString(Charsets.UTF_8)
                val s = LlmLib.nativeLastStats(handle) ?: LongArray(5)
                Run(out, inputTokens, maxTokens, s[0], s[1], s[2], s[3], s[4], 0, false)
            }
        }
        return run.copy(totalMs = (System.nanoTime() - t0) / 1_000_000, timedOut = late)
    }

    /**
     * Read the system prompt into the KV cache, so that the first correction is fast.
     * This is a short run with a one-word text. The app ignores the answer.
     */
    suspend fun warmUp() {
        val run = correct("שלום", emptyList(), LlmCorrection.TIMEOUT_MS * 4)
        Log.i(TAG, "llm warm-up: prompt=${run.promptTokens} tokens, ${run.promptMs} ms, " +
            "gen=${run.generatedTokens} tokens, ${run.generateMs} ms")
    }

    /** Free the model. A run that is in progress stops first. */
    fun close() {
        abort()
        executor.execute { LlmLib.nativeFree(handle) }
        executor.shutdown()
    }

    companion object {
        /** Load the model file. This takes some seconds. Return null if the load fails. */
        suspend fun load(file: File, threads: Int): LlmModel? = withContext(Dispatchers.IO) {
            val t0 = System.nanoTime()
            val handle = LlmLib.nativeLoad(file.absolutePath, LlmCorrection.N_CTX, threads)
            val ms = (System.nanoTime() - t0) / 1_000_000
            Log.i(TAG, "llm load: ${file.name}, ${file.length() / 1_000_000} MB, $ms ms, threads=$threads, ok=${handle != 0L}")
            if (handle == 0L) null else LlmModel(handle, file, threads)
        }
    }
}
