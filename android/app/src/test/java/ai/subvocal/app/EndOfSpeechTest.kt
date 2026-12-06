package ai.subvocal.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

class EndOfSpeechTest {
    private val rate = EndOfSpeech.RATE

    private fun silence(seconds: Double, amp: Float = 0.001f) =
        FloatArray((seconds * rate).toInt()) { if (it % 2 == 0) amp else -amp }

    private fun tone(seconds: Double, amp: Float = 0.2f) =
        FloatArray((seconds * rate).toInt()) { (amp * sin(2 * PI * 220 * it / rate)).toFloat() }

    /** Feed the audio in pieces of 0.1 s, as the app does. Return the first result that is not CONTINUE. */
    private fun feed(vad: EndOfSpeech, audio: FloatArray): Pair<EndOfSpeech.Result, Double> {
        var i = 0
        while (i < audio.size) {
            val to = minOf(audio.size, i + rate / 10)
            val r = vad.add(audio, i, to)
            i = to
            if (r != EndOfSpeech.Result.CONTINUE) return r to i / rate.toDouble()
        }
        return EndOfSpeech.Result.CONTINUE to i / rate.toDouble()
    }

    @Test
    fun speechThenOneSecondOfSilenceEnds() {
        val vad = EndOfSpeech()
        val (r, t) = feed(vad, silence(0.5) + tone(2.0) + silence(3.0))
        assertEquals(EndOfSpeech.Result.END, r)
        assertTrue(vad.heardSpeech)
        // The end comes 1.0 s after the speech, at a step of 0.1 s.
        assertTrue("t=$t", t in 3.5..3.6)
    }

    @Test
    fun aShortPauseInTheSpeechDoesNotEnd() {
        val vad = EndOfSpeech()
        val (r, _) = feed(vad, tone(1.0) + silence(0.7) + tone(1.0))
        assertEquals(EndOfSpeech.Result.CONTINUE, r)
    }

    @Test
    fun silenceBeforeTheSpeechDoesNotEnd() {
        val vad = EndOfSpeech()
        val (r, _) = feed(vad, silence(5.0))
        assertEquals(EndOfSpeech.Result.CONTINUE, r)
        assertFalse(vad.heardSpeech)
    }

    @Test
    fun aClickShorterThanTheMinimumIsNotSpeech() {
        val vad = EndOfSpeech()
        val (r, _) = feed(vad, silence(1.0) + tone(0.1) + silence(2.0))
        assertEquals(EndOfSpeech.Result.CONTINUE, r)
        assertFalse(vad.heardSpeech)
    }

    @Test
    fun fifteenSecondsIsTheMaximum() {
        val vad = EndOfSpeech()
        val (r, t) = feed(vad, tone(20.0))
        assertEquals(EndOfSpeech.Result.MAX, r)
        assertEquals(15.0, t, 0.001)
        val quiet = EndOfSpeech()
        assertEquals(EndOfSpeech.Result.MAX, feed(quiet, silence(16.0)).first)
        assertFalse(quiet.heardSpeech)
    }

    @Test
    fun loudNoiseRaisesTheThreshold() {
        // A constant noise at -26 dBFS is not speech. Speech 12 dB above it is speech.
        val vad = EndOfSpeech()
        val noise = silence(1.0, 0.05f)
        assertEquals(EndOfSpeech.Result.CONTINUE, feed(vad, noise).first)
        assertFalse(vad.heardSpeech)
        val (r, _) = feed(vad, tone(1.0, 0.3f) + silence(1.5, 0.05f))
        assertEquals(EndOfSpeech.Result.END, r)
    }
}
