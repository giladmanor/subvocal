package ai.subvocal.app

import java.io.File
import java.util.Properties

/**
 * The voice settings of the user: the TTS engine, the voice, the speech rate, and the pitch.
 * A null engine means "Google if it is installed, else the system default".
 * A null voice means "the default voice of the engine for he-IL".
 * [llm] turns the on-device LLM correction on or off (v4). It has effect only if the model file exists.
 * This file has no Android code, so that the unit tests can run on the laptop.
 */
data class VoiceSettings(
    val engine: String? = null,
    val voice: String? = null,
    val rate: Float = DEFAULT_RATE,
    val pitch: Float = DEFAULT_PITCH,
    val llm: Boolean = true,
) {
    /** The same settings, with the rate and the pitch in the permitted range. */
    fun clamped(): VoiceSettings = copy(rate = clampValue(rate), pitch = clampValue(pitch))

    companion object {
        const val MIN_VALUE = 0.5f
        const val MAX_VALUE = 2.0f
        const val DEFAULT_RATE = 1.0f
        const val DEFAULT_PITCH = 1.0f
        /** The slider moves in steps of 0.05. */
        const val STEP = 0.05f
        const val GOOGLE_ENGINE = "com.google.android.tts"
        const val DEFAULT_SAMPLE = "שלום, זה הקול שלי. מה שלומך?"

        /** Put the value in the range 0.5 to 2.0. A value that is not a number becomes 1.0. */
        fun clampValue(value: Float): Float =
            if (value.isNaN()) 1.0f else value.coerceIn(MIN_VALUE, MAX_VALUE)

        /** Round the value to the nearest step of the slider. */
        fun roundToStep(value: Float): Float =
            clampValue(Math.round(value / STEP) * STEP).let { Math.round(it * 100f) / 100f }

        /** The text of a value on the screen, for example "1.25". */
        fun format(value: Float): String = String.format(java.util.Locale.US, "%.2f", value)

        /**
         * The engine that the app uses. The saved engine has priority if it is installed.
         * Then Google, if it is installed. Else null: the system default engine.
         */
        fun chooseEngine(saved: String?, installed: Collection<String>): String? = when {
            saved != null && saved in installed -> saved
            GOOGLE_ENGINE in installed -> GOOGLE_ENGINE
            else -> null
        }
    }
}

/** The saved voice settings. The file is a Java properties file in the private storage of the app. */
class VoiceSettingsStore(private val file: File) {
    /** The saved settings, or the defaults if the file does not exist or is not correct. */
    fun load(): VoiceSettings {
        if (!file.isFile) return VoiceSettings()
        val p = Properties()
        runCatching { file.inputStream().use { p.load(it.reader(Charsets.UTF_8)) } }.onFailure { return VoiceSettings() }
        return VoiceSettings(
            engine = p.getProperty(KEY_ENGINE)?.takeIf { it.isNotBlank() },
            voice = p.getProperty(KEY_VOICE)?.takeIf { it.isNotBlank() },
            rate = p.getProperty(KEY_RATE)?.toFloatOrNull() ?: VoiceSettings.DEFAULT_RATE,
            pitch = p.getProperty(KEY_PITCH)?.toFloatOrNull() ?: VoiceSettings.DEFAULT_PITCH,
            llm = p.getProperty(KEY_LLM)?.toBooleanStrictOrNull() ?: true,
        ).clamped()
    }

    fun save(settings: VoiceSettings) {
        val s = settings.clamped()
        val p = Properties()
        s.engine?.let { p.setProperty(KEY_ENGINE, it) }
        s.voice?.let { p.setProperty(KEY_VOICE, it) }
        p.setProperty(KEY_RATE, s.rate.toString())
        p.setProperty(KEY_PITCH, s.pitch.toString())
        p.setProperty(KEY_LLM, s.llm.toString())
        file.parentFile?.mkdirs()
        // Write a temporary file first, so that a stop of the app cannot leave half a file.
        val tmp = File(file.parentFile, file.name + ".tmp")
        tmp.writer(Charsets.UTF_8).use { p.store(it, "Subvocal voice settings") }
        if (!tmp.renameTo(file)) {
            file.delete()
            tmp.renameTo(file)
        }
    }

    private companion object {
        const val KEY_ENGINE = "engine"
        const val KEY_VOICE = "voice"
        const val KEY_RATE = "rate"
        const val KEY_PITCH = "pitch"
        const val KEY_LLM = "llm"
    }
}

/** The data of one TTS voice, without the Android class. */
data class VoiceInfo(
    val name: String,
    /** The BCP 47 tag of the locale, for example "he-IL". */
    val locale: String,
    val quality: Int,
    val network: Boolean,
    val notInstalled: Boolean,
) {
    /** The text for the log. */
    fun describe(): String =
        "$name locale=$locale quality=$quality network=$network installed=${!notInstalled}"
}

/**
 * One TTS engine. [hebrew] is null before the app knows if the engine has Hebrew.
 * [usable] is false for an engine that the package manager shows but TextToSpeech cannot open.
 */
data class EngineInfo(val name: String, val label: String, val hebrew: Boolean? = null, val usable: Boolean = true)

/** One row of the voice list on the screen. */
data class VoiceItem(val info: VoiceInfo, val label: String, val marks: List<String>)

/** The voice filter and the Hebrew labels of the voice tab. */
object Voices {
    // The same values as android.speech.tts.Voice.QUALITY_*.
    const val QUALITY_VERY_LOW = 100
    const val QUALITY_LOW = 200
    const val QUALITY_NORMAL = 300
    const val QUALITY_HIGH = 400
    const val QUALITY_VERY_HIGH = 500

    /** True for a Hebrew locale. Java can give the old code "iw" for Hebrew. */
    fun isHebrew(localeTag: String): Boolean {
        val language = localeTag.substringBefore('-').substringBefore('_').lowercase()
        return language == "he" || language == "iw"
    }

    /** The Hebrew voices, sorted by name, so that the numbers on the screen stay the same. */
    fun hebrew(all: List<VoiceInfo>): List<VoiceInfo> =
        all.filter { isHebrew(it.locale) }.sortedBy { it.name }

    fun qualityLabel(quality: Int): String = when {
        quality >= QUALITY_HIGH -> "איכות גבוהה"
        quality >= QUALITY_NORMAL -> "איכות רגילה"
        else -> "איכות נמוכה"
    }

    /** The marks of a voice: offline or network, installed or not, and the quality. */
    fun marks(v: VoiceInfo): List<String> = listOfNotNull(
        if (v.network) "דרך הרשת" else "ללא רשת",
        if (v.notInstalled) "לא מותקן" else null,
        qualityLabel(v.quality),
    )

    /** The rows of the voice list: "קול 1", "קול 2", and the marks of each voice. */
    fun items(all: List<VoiceInfo>): List<VoiceItem> =
        hebrew(all).mapIndexed { i, v -> VoiceItem(v, "קול ${i + 1}", marks(v)) }

    /**
     * The voice that the app can use. Return the saved name if the engine has it.
     * Return null (the default voice) if the name is null or if the engine does not have it.
     */
    fun resolve(saved: String?, available: List<VoiceInfo>): String? =
        saved?.takeIf { name -> available.any { it.name == name } }

    /** The name of a TTS error code (TextToSpeech.ERROR_*), for the log. */
    fun errorName(code: Int): String = when (code) {
        -1 -> "ERROR"
        -3 -> "ERROR_SYNTHESIS"
        -4 -> "ERROR_SERVICE"
        -5 -> "ERROR_OUTPUT"
        -6 -> "ERROR_NETWORK"
        -7 -> "ERROR_NETWORK_TIMEOUT"
        -8 -> "ERROR_INVALID_REQUEST"
        -9 -> "ERROR_NOT_INSTALLED_YET"
        else -> "UNKNOWN"
    }
}
