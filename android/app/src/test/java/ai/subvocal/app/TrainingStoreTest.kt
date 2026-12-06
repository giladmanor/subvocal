package ai.subvocal.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.time.OffsetDateTime

class TrainingStoreTest {
    @get:Rule val tmp = TemporaryFolder()

    private val card = TrainingCard("S042", "sentence", "שָׁלוֹם.", "שלום.")
    private val word = TrainingCard("P01", "word", "שִׁיר", "שיר")
    private val now = OffsetDateTime.parse("2026-12-06T10:15:30.500+02:00")

    @Test
    fun saveWritesTheWavAndTheIndexAndLoadReadsThemAgain() {
        val dir = File(tmp.root, "recordings")
        val store = TrainingStore(dir).load()
        val a = store.save(card, FloatArray(16000) { 0.5f }, "silence", now)
        val b = store.save(card, FloatArray(8000), "next", now)
        store.save(word, FloatArray(4000), "max", now)
        assertEquals("S042_1.wav", a.file)
        assertEquals("S042_2.wav", b.file)
        assertEquals(1.0, a.seconds, 1e-9)
        assertEquals("2026-12-06T10:15:30+02:00", a.time)
        // No temporary file stays.
        assertEquals(setOf("S042_1.wav", "S042_2.wav", "P01_1.wav", "index.tsv"), dir.list()!!.toSet())

        // A new store reads the same folder, as after a restart or an update of the app.
        val again = TrainingStore(dir).load()
        assertEquals(store.all, again.all)
        assertEquals(mapOf("S042" to 2, "P01" to 1), again.counts())
        assertTrue(File(dir, "index.tsv").readText().startsWith("file\tid\tkind\ttake\tseconds\ttime\tend\ttext\tplain\n"))
    }

    @Test
    fun saveNeverWritesOverAFile() {
        val dir = tmp.newFolder("recordings")
        File(dir, "S042_1.wav").writeText("old")
        val take = TrainingStore(dir).load().save(card, FloatArray(10), "silence", now)
        assertEquals("S042_2.wav", take.file)
        assertEquals("old", File(dir, "S042_1.wav").readText())
    }

    @Test
    fun theWavHeaderIs16kHzMono16Bit() {
        val bytes = TrainingStore.wav(floatArrayOf(0f, 1f, -1f, 2f))
        assertEquals(44 + 8, bytes.size)
        assertArrayEquals("RIFF".toByteArray(), bytes.copyOfRange(0, 4))
        val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(1, b.getShort(22).toInt())        // channels
        assertEquals(16000, b.getInt(24))              // rate
        assertEquals(16, b.getShort(34).toInt())       // bits
        assertEquals(8, b.getInt(40))                  // data size
        assertEquals(32767, b.getShort(46).toInt())
        assertEquals(-32767, b.getShort(48).toInt())
        assertEquals(32767, b.getShort(50).toInt())    // clipped
    }
}
