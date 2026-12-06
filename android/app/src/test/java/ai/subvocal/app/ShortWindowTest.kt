package ai.subvocal.app

import org.junit.Assert.assertEquals
import org.junit.Test

class ShortWindowTest {
    private val w = ShortWindow(samplesPerPosition = 320, margin = 64, bucket = 64, max = 1500)

    /** The expected values come from audio_ctx() in subvocal/short_window.py. */
    @Test
    fun sameAsPythonRule() {
        assertEquals(128, w.audioCtx(16000))
        assertEquals(320, w.audioCtx(65760))
        assertEquals(704, w.audioCtx(16000 * 12))
        assertEquals(1500, w.audioCtx(16000 * 40))
        assertEquals(64, w.audioCtx(0))
    }
}
