package ai.subvocal.app

import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class PresetStoreTest {
    @get:Rule val tmp = TemporaryFolder()

    @Test
    fun aMissingFileGivesAnEmptyList() {
        assertEquals(emptyList<String>(), PresetStore(File(tmp.root, "presets.txt")).load())
    }

    @Test
    fun saveAndLoadKeepTheSentencesAndTheOrder() {
        val file = File(tmp.root, "sub/presets.txt")
        val list = listOf("אני צריך עזרה", "תודה רבה!", "ג׳ירפה, \"ציטוט\" ו-123")
        PresetStore(file).save(list)
        // A new store reads the same file, as after a restart of the app.
        assertEquals(list, PresetStore(file).load())
        PresetStore(file).save(emptyList())
        assertEquals(emptyList<String>(), PresetStore(file).load())
    }

    @Test
    fun addCleansTheTextAndSkipsBlanksAndRepeats() {
        var list = PresetStore.add(emptyList(), "  שלום \n עולם  ")
        assertEquals(listOf("שלום עולם"), list)
        list = PresetStore.add(list, "   ")
        list = PresetStore.add(list, "שלום עולם")
        assertEquals(listOf("שלום עולם"), list)
        list = PresetStore.add(list, "בוקר טוב")
        assertEquals(listOf("שלום עולם", "בוקר טוב"), list)
    }

    @Test
    fun removeTakesTheIndex() {
        val list = listOf("א", "ב", "ג")
        assertEquals(listOf("א", "ג"), PresetStore.remove(list, 1))
        assertEquals(list, PresetStore.remove(list, 5))
    }

    @Test
    fun aLineBreakInASentenceCannotBreakTheFile() {
        val file = File(tmp.root, "presets.txt")
        val list = PresetStore.add(emptyList(), "שורה\nשנייה")
        PresetStore(file).save(list)
        assertEquals(listOf("שורה שנייה"), PresetStore(file).load())
    }
}
