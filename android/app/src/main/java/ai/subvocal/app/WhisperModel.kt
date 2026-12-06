package ai.subvocal.app

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.ceil
import kotlin.math.min

private const val TAG = "Subvocal"

/**
 * One whisper.cpp model. All runs use one thread, because a whisper context cannot do two
 * runs at the same time. A partial run can stop early; the final run cannot stop.
 *
 * The model has two states (see WhisperLib). Each state keeps the encoder output of its last run.
 * A normal final run uses SLOT_FINAL. The partial runs and the second recording of a correction
 * use SLOT_LIVE. Thus the correction can score a text against both recordings.
 */
class WhisperModel private constructor(private val handle: Long, val file: File, val info: ModelInfo) {
    private val dispatcher = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    val threads: Int = CpuInfo.whisperThreads()

    @Volatile private var partialsAllowed = true

    /** Let partial runs start again (when the user presses the button). */
    fun allowPartials() {
        partialsAllowed = true
        WhisperLib.nativeSetAbort(handle, false)
    }

    /** Stop the partial run that is in progress, and do not start a new one. */
    fun stopPartials() {
        partialsAllowed = false
        WhisperLib.nativeSetAbort(handle, true)
    }

    /** The encoder window of the final run: the short window only if model.json says so. */
    fun finalAudioCtx(nSamples: Int): Int =
        if (info.finalShort) info.window!!.audioCtx(nSamples) else 0

    /**
     * Transcribe 16 kHz mono samples. Return null if a partial run stopped.
     * A partial run always uses a short encoder window (faster). The final run uses the short
     * window only for a model that was trained for it (see ModelInfo).
     * The slot selects the state. Default: SLOT_LIVE for a partial run, SLOT_FINAL for a final run.
     */
    suspend fun transcribe(
        samples: FloatArray, partial: Boolean, slot: Int = defaultSlot(partial),
    ): String? = withContext(dispatcher) {
        if (partial && !partialsAllowed) return@withContext null
        val n = samples.size
        val audioCtx = if (partial) info.window?.audioCtx(n) ?: partialAudioCtx(n) else finalAudioCtx(n)
        val maxTokens = when {
            partial -> partialMaxTokens(n)
            audioCtx > 0 -> finalMaxTokens(n)
            else -> 0
        }
        val bytes = WhisperLib.nativeTranscribe(handle, slot, samples, threads, audioCtx, maxTokens, partial)
        bytes?.toString(Charsets.UTF_8)?.trim()
    }

    /** The text tokens of the last transcription on the slot. Call it after transcribe(). */
    suspend fun lastTokens(slot: Int): List<Int> = withContext(dispatcher) {
        WhisperLib.nativeLastTokens(handle, slot)?.toList().orEmpty()
    }

    /**
     * Decode the last recording of the slot again, with the prompt tokens before the start tokens.
     * The encoder does not run again, so this takes only the time of the decoder.
     * Return the text and its tokens, or null if the decoder failed.
     */
    suspend fun decodeWithPrompt(slot: Int, prompt: List<Int>, nSamples: Int): Pair<String, List<Int>>? =
        withContext(dispatcher) {
            val maxTokens = if (finalAudioCtx(nSamples) > 0) finalMaxTokens(nSamples) else 0
            val tokens = WhisperLib.nativeDecodeWithPrompt(handle, slot, prompt.toIntArray(), maxTokens, threads)
                ?: return@withContext null
            val text = WhisperLib.nativeTokensToText(handle, tokens)?.toString(Charsets.UTF_8)?.trim().orEmpty()
            text to tokens.toList()
        }

    /** The forced score of the tokens against the last recording of the slot, or null. */
    suspend fun score(slot: Int, tokens: List<Int>): Correction.TokenScore? = withContext(dispatcher) {
        WhisperLib.nativeScore(handle, slot, tokens.toIntArray(), threads)
            ?.let { Correction.TokenScore(it[0], it[1].toInt()) }
    }

    private fun defaultSlot(partial: Boolean) = if (partial) WhisperLib.SLOT_LIVE else WhisperLib.SLOT_FINAL

    fun close() {
        WhisperLib.nativeFree(handle)
        dispatcher.close()
    }

    companion object {
        /** Load the model file. This takes several seconds. Return null if the load fails. */
        suspend fun load(file: File): WhisperModel? = withContext(Dispatchers.IO) {
            Log.i(TAG, "system info: ${WhisperLib.nativeSystemInfo()}")
            val t0 = System.nanoTime()
            val handle = WhisperLib.nativeInit(file.absolutePath)
            val ms = (System.nanoTime() - t0) / 1_000_000
            Log.i(TAG, "model load: ${file.name}, ${file.length() / 1_000_000} MB, $ms ms, ok=${handle != 0L}")
            val info = ModelInfo.read(file)
            Log.i(TAG, "model info: run=${info.run}, finalShort=${info.finalShort}, window=${info.window}")
            if (handle == 0L) null else WhisperModel(handle, file, info)
        }

        /**
         * With a short encoder window, the decoder does not stop at the end of the audio and
         * repeats the text. Thus a partial run stops after about 8 tokens for each second.
         */
        private fun partialMaxTokens(nSamples: Int): Int = (nSamples / 2000) + 8

        /**
         * The token limit of a final run with the short window: 10 tokens for each second, plus 16.
         * The training texts have at most 6 tokens for each second. The limit stops a repeat.
         * It is the same as token_limit() in subvocal/eval_ggml.py.
         */
        private fun finalMaxTokens(nSamples: Int): Int = (nSamples / 1600) + 16

        /**
         * The partial window for a model with no model.json. The encoder window has 1500 frames
         * for 30 s (50 frames for each second). A short window is about 7 times faster. But a model
         * that was not trained for it repeats the text: on the 36 test clips with no token limit,
         * the CER was 0.81 against 0.06. See docs/android/short-window.md.
         */
        private fun partialAudioCtx(nSamples: Int): Int {
            val frames = ceil(nSamples / 320.0).toInt() + 64
            return min(1500, frames)
        }
    }
}
