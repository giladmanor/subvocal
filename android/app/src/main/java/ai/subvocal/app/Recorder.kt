package ai.subvocal.app

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

/**
 * Records 16 kHz mono audio with AudioRecord while the user holds the button. The training screen
 * also uses it. Only one Recorder can record at a time: [start] returns false if another Recorder
 * has the microphone.
 */
class Recorder {
    private val lock = Object()
    private var buffer = FloatArray(SAMPLE_RATE * 10)
    private var size = 0
    @Volatile private var running = false
    private var worker: Thread? = null
    /** True while this Recorder has the microphone lock [inUse]. */
    private var owner = false

    /** The caller must have the RECORD_AUDIO permission. */
    @SuppressLint("MissingPermission")
    fun start(): Boolean {
        if (owner || !inUse.compareAndSet(false, true)) return false
        owner = true
        if (!open()) {
            release()
            return false
        }
        return true
    }

    @SuppressLint("MissingPermission")
    private fun open(): Boolean {
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
        )
        if (minBuf <= 0) return false
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, SAMPLE_RATE),
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            return false
        }
        synchronized(lock) { size = 0 }
        running = true
        rec.startRecording()
        worker = thread(name = "recorder") {
            val chunk = ShortArray(SAMPLE_RATE / 10)
            while (running) {
                val n = rec.read(chunk, 0, chunk.size)
                if (n > 0) append(chunk, n)
            }
            rec.stop()
            rec.release()
        }
        return true
    }

    private fun append(chunk: ShortArray, n: Int) = synchronized(lock) {
        if (size + n > buffer.size) buffer = buffer.copyOf(maxOf(buffer.size * 2, size + n))
        for (i in 0 until n) buffer[size + i] = chunk[i] / 32768f
        size += n
    }

    /** A copy of the audio so far. */
    fun snapshot(): FloatArray = synchronized(lock) { buffer.copyOf(size) }

    /** Stop the recording and return all the audio. */
    fun stop(): FloatArray {
        running = false
        worker?.join(1000)
        worker = null
        release()
        return snapshot()
    }

    private fun release() {
        if (owner) {
            owner = false
            inUse.set(false)
        }
    }

    companion object {
        const val SAMPLE_RATE = 16000

        /** The microphone lock of the app. The PTT screen and the training screen share it. */
        private val inUse = AtomicBoolean(false)
    }
}
