package ai.subvocal.app

import kotlin.math.max
import kotlin.math.sqrt

/**
 * A simple energy VAD for the training screen. It finds the end of one card recording.
 *
 * The detector cuts the audio into frames of [FRAME] samples (20 ms at 16 kHz). A frame is
 * speech if its RMS level is more than the threshold. The threshold is the highest of
 * [MIN_SPEECH_RMS] and [NOISE_FACTOR] times the noise floor. The noise floor is the lowest frame
 * RMS so far (at least [MIN_FLOOR]). The detector ignores the first [IGNORE_START] samples,
 * because the microphone can give a click at the start.
 *
 * The result:
 * - [Result.END]: the speaker spoke for [MIN_SPEECH] samples or more, and then was silent for
 *   [END_SILENCE] samples (1.0 s).
 * - [Result.MAX]: the recording has [MAX_SAMPLES] samples (15 s).
 * - [Result.CONTINUE]: the recording continues.
 *
 * [heardSpeech] tells if the recording has speech. The app saves a take only if it is true.
 */
class EndOfSpeech {
    enum class Result { CONTINUE, END, MAX }

    var samples = 0; private set
    var speechSamples = 0; private set
    /** The RMS level of the last frame (full scale = 1), for the level bar of the screen. */
    var level = 0f; private set
    val heardSpeech: Boolean get() = speechSamples >= MIN_SPEECH

    private var silenceRun = 0
    private var floor = Float.MAX_VALUE
    private val frame = FloatArray(FRAME)
    private var filled = 0

    /** Add new audio. The detector keeps a part frame for the next call. */
    fun add(audio: FloatArray, from: Int = 0, to: Int = audio.size): Result {
        for (i in from until to) {
            frame[filled++] = audio[i]
            if (filled == FRAME) {
                onFrame()
                filled = 0
            }
        }
        return result()
    }

    fun result(): Result = when {
        samples >= MAX_SAMPLES -> Result.MAX
        heardSpeech && silenceRun >= END_SILENCE -> Result.END
        else -> Result.CONTINUE
    }

    private fun onFrame() {
        var sum = 0.0
        for (x in frame) sum += x * x
        val rms = sqrt(sum / FRAME).toFloat()
        level = rms
        samples += FRAME
        if (samples <= IGNORE_START) return
        floor = minOf(floor, max(rms, MIN_FLOOR))
        if (rms > max(MIN_SPEECH_RMS, floor * NOISE_FACTOR)) {
            speechSamples += FRAME
            silenceRun = 0
        } else {
            silenceRun += FRAME
        }
    }

    companion object {
        const val RATE = Recorder.SAMPLE_RATE
        const val FRAME = RATE / 50                 // 20 ms
        const val IGNORE_START = RATE / 10          // 0.1 s
        const val MIN_SPEECH = RATE * 3 / 10        // 0.3 s of speech frames in total
        const val END_SILENCE = RATE                // 1.0 s of silence after the speech
        const val MAX_SAMPLES = RATE * 15           // 15 s
        const val MIN_SPEECH_RMS = 0.01f            // -40 dBFS
        const val MIN_FLOOR = 0.0005f               // -66 dBFS
        const val NOISE_FACTOR = 3f                 // +9.5 dB above the noise floor
    }
}
