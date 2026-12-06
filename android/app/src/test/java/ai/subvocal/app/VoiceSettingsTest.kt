package ai.subvocal.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class VoiceSettingsTest {
    @get:Rule val tmp = TemporaryFolder()

    private fun voice(name: String, locale: String = "he-IL", quality: Int = 400, network: Boolean = false, notInstalled: Boolean = false) =
        VoiceInfo(name, locale, quality, network, notInstalled)

    @Test
    fun theDefaultsAreTheEngineDefaultVoiceAndOne() {
        val s = VoiceSettings()
        assertNull(s.engine)
        assertNull(s.voice)
        assertEquals(1.0f, s.rate)
        assertEquals(1.0f, s.pitch)
    }

    @Test
    fun clampKeepsTheValuesInTheRange() {
        assertEquals(0.5f, VoiceSettings.clampValue(0.1f))
        assertEquals(2.0f, VoiceSettings.clampValue(9f))
        assertEquals(1.3f, VoiceSettings.clampValue(1.3f))
        assertEquals(1.0f, VoiceSettings.clampValue(Float.NaN))
        assertEquals(VoiceSettings(rate = 2.0f, pitch = 0.5f), VoiceSettings(rate = 3f, pitch = 0f).clamped())
    }

    @Test
    fun roundToStepGivesStepsOfFiveHundredths() {
        assertEquals(1.25f, VoiceSettings.roundToStep(1.2400001f))
        assertEquals(0.5f, VoiceSettings.roundToStep(0.4f))
        assertEquals(2.0f, VoiceSettings.roundToStep(2.03f))
        assertEquals("1.25", VoiceSettings.format(1.25f))
    }

    @Test
    fun chooseEnginePrefersTheSavedEngineThenGoogle() {
        val g = VoiceSettings.GOOGLE_ENGINE
        val samsung = "com.samsung.SMT"
        assertEquals(samsung, VoiceSettings.chooseEngine(samsung, listOf(samsung, g)))
        assertEquals(g, VoiceSettings.chooseEngine(null, listOf(samsung, g)))
        // A saved engine that is not installed any more.
        assertEquals(g, VoiceSettings.chooseEngine("gone.engine", listOf(samsung, g)))
        assertNull(VoiceSettings.chooseEngine(null, listOf(samsung)))
    }

    @Test
    fun aMissingFileGivesTheDefaults() {
        assertEquals(VoiceSettings(), VoiceSettingsStore(File(tmp.root, "voice.properties")).load())
    }

    @Test
    fun saveAndLoadKeepTheSettings() {
        val file = File(tmp.root, "sub/voice.properties")
        val s = VoiceSettings("com.google.android.tts", "he-il-x-heb-local", 1.35f, 0.8f)
        VoiceSettingsStore(file).save(s)
        assertEquals(s, VoiceSettingsStore(file).load())
        VoiceSettingsStore(file).save(VoiceSettings())
        assertEquals(VoiceSettings(), VoiceSettingsStore(file).load())
    }

    @Test
    fun badValuesInTheFileGiveDefaultsOrClampedValues() {
        val file = File(tmp.root, "voice.properties")
        file.writeText("rate=fast\npitch=7\nvoice=\n")
        assertEquals(VoiceSettings(rate = 1.0f, pitch = 2.0f), VoiceSettingsStore(file).load())
    }

    @Test
    fun isHebrewAcceptsHeAndIw() {
        assertTrue(Voices.isHebrew("he-IL"))
        assertTrue(Voices.isHebrew("iw-IL"))
        assertTrue(Voices.isHebrew("he"))
        assertTrue(Voices.isHebrew("iw_IL"))
        assertFalse(Voices.isHebrew("hi-IN"))
        assertFalse(Voices.isHebrew("en-US"))
        assertFalse(Voices.isHebrew("heb"))
    }

    @Test
    fun itemsKeepOnlyHebrewAndNumberThemByName() {
        val items = Voices.items(
            listOf(
                voice("he-il-x-heb-network", network = true),
                voice("en-us-x-sfg-local", locale = "en-US"),
                voice("he-il-x-heb-local", quality = 300, notInstalled = true),
            ),
        )
        assertEquals(listOf("he-il-x-heb-local", "he-il-x-heb-network"), items.map { it.info.name })
        assertEquals(listOf("קול 1", "קול 2"), items.map { it.label })
        assertEquals(listOf("ללא רשת", "לא מותקן", "איכות רגילה"), items[0].marks)
        assertEquals(listOf("דרך הרשת", "איכות גבוהה"), items[1].marks)
    }

    @Test
    fun qualityLabels() {
        assertEquals("איכות גבוהה", Voices.qualityLabel(Voices.QUALITY_VERY_HIGH))
        assertEquals("איכות גבוהה", Voices.qualityLabel(Voices.QUALITY_HIGH))
        assertEquals("איכות רגילה", Voices.qualityLabel(Voices.QUALITY_NORMAL))
        assertEquals("איכות נמוכה", Voices.qualityLabel(Voices.QUALITY_LOW))
    }

    @Test
    fun resolveFallsBackToTheDefaultVoice() {
        val list = listOf(voice("a"), voice("b"))
        assertEquals("b", Voices.resolve("b", list))
        assertNull(Voices.resolve("gone", list))
        assertNull(Voices.resolve(null, list))
    }

    @Test
    fun errorNames() {
        assertEquals("ERROR_SERVICE", Voices.errorName(-4))
        assertEquals("ERROR_NETWORK", Voices.errorName(-6))
        assertEquals("UNKNOWN", Voices.errorName(42))
    }
}
