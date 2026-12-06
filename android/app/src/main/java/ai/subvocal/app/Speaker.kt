package ai.subvocal.app

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import android.util.Log
import java.util.Locale

private const val TAG = "Subvocal"

/**
 * Android TextToSpeech with the Hebrew voice (he-IL) and the voice settings of the user.
 * Call all functions on the main thread. [events] can come on other threads.
 */
class Speaker(context: Context, settings: VoiceSettings, private val events: Events) {
    enum class State { LOADING, READY, MISSING_HEBREW, FAILED }

    interface Events {
        fun onState(state: State)

        /** The Hebrew voices of the engine. [missing] is the saved voice that the engine does not have. */
        fun onVoices(engine: String?, voices: List<VoiceInfo>, missing: String?)

        fun onEngines(engines: List<EngineInfo>)

        /** The engine could not speak an utterance. [code] is a TextToSpeech.ERROR_* value. */
        fun onError(code: Int)
    }

    private val app = context.applicationContext
    private val locale = Locale.forLanguageTag("he-IL")
    private var tts: TextToSpeech? = null
    private var settings = settings.clamped()

    /** Each new TextToSpeech gets a new number. The callbacks of an old instance do nothing. */
    private var generation = 0
    private var utterance = 0
    private val loggedEngines = mutableSetOf<String>()
    private var engines: List<EngineInfo> = emptyList()
    private var probed = false

    /** The package name of the engine in use, or null for the system default. */
    var engine: String? = null
        private set
    var state = State.LOADING
        private set

    private val progress = object : UtteranceProgressListener() {
        override fun onStart(utteranceId: String?) {}
        override fun onDone(utteranceId: String?) {}

        @Deprecated("Deprecated in Java")
        override fun onError(utteranceId: String?) {
            // Old engines call only this function. It has no error code.
            report(utteranceId, TextToSpeech.ERROR)
        }

        override fun onError(utteranceId: String?, errorCode: Int) {
            report(utteranceId, errorCode)
        }
    }

    init {
        open()
    }

    /** The package names of the installed TTS engines. The manifest declares the query. */
    private fun installedEngines(): List<String> =
        app.packageManager.queryIntentServices(Intent(TextToSpeech.Engine.INTENT_ACTION_TTS_SERVICE), 0)
            .mapNotNull { it.serviceInfo?.packageName }

    /** Make a new TextToSpeech for the engine of the settings. */
    private fun open() {
        val gen = ++generation
        tts?.shutdown()
        tts = null
        // Samsung phones often use Samsung TTS as the default engine. It has no Hebrew voice.
        // Thus the app uses the Google engine when it is installed, if the user did not select an engine.
        val pkg = VoiceSettings.chooseEngine(settings.engine, installedEngines())
        engine = pkg
        setState(State.LOADING)
        tts = TextToSpeech(app, { status -> if (gen == generation) onInit(status) }, pkg)
    }

    private fun onInit(status: Int) {
        val t = tts ?: return
        if (status != TextToSpeech.SUCCESS) {
            Log.w(TAG, "tts: init failed, status=$status, engine=$engine")
            setState(State.FAILED)
            return
        }
        if (engine == null) engine = t.defaultEngine
        t.setOnUtteranceProgressListener(progress)
        setup(t)
        // getEngines() can miss an engine that the package manager shows. Use both lists.
        val listed = t.engines.map { EngineInfo(it.name, it.label) }
        val pm = app.packageManager
        val extra = installedEngines().distinct().filter { name -> listed.none { it.name == name } }.map { name ->
            val label = runCatching { pm.getApplicationLabel(pm.getApplicationInfo(name, 0)).toString() }.getOrDefault(name)
            // TextToSpeech cannot open an engine that getEngines() does not list (it opens the
            // default engine instead). Thus the app cannot use or probe this engine.
            EngineInfo(name, label, hebrew = false, usable = false)
        }
        engines = listed + extra
        Log.i(TAG, "tts engines (getEngines): " + listed.joinToString { "${it.name} (${it.label})" })
        Log.i(TAG, "tts engines (package manager): " + installedEngines().joinToString())
        events.onEngines(engines)
        if (!probed) {
            probed = true
            probeEngines()
        }
    }

    /** Set the language and the voice, read the voices, and set the state. */
    private fun setup(t: TextToSpeech) {
        val lang = t.setLanguage(locale)
        val voices = readVoices(t)
        val hebrew = Voices.hebrew(voices)
        val e = engine ?: ""
        if (loggedEngines.add(e)) {
            Log.i(TAG, "tts: ${hebrew.size} Hebrew voices of $e (of ${voices.size} voices)")
            hebrew.forEach { Log.i(TAG, "tts voice: ${it.describe()}") }
        }
        val missing = apply(t)
        val next = when (lang) {
            TextToSpeech.LANG_MISSING_DATA, TextToSpeech.LANG_NOT_SUPPORTED -> State.MISSING_HEBREW
            else -> State.READY
        }
        Log.i(TAG, "tts: $next, engine=$e, voice=${t.voice?.name}, rate=${settings.rate}, pitch=${settings.pitch}")
        setState(next)
        events.onVoices(engine, hebrew, missing)
    }

    private fun readVoices(t: TextToSpeech): List<VoiceInfo> =
        runCatching { t.voices.orEmpty() }.getOrDefault(emptySet<Voice>()).map {
            VoiceInfo(
                name = it.name,
                locale = it.locale.toLanguageTag(),
                quality = it.quality,
                network = it.isNetworkConnectionRequired,
                notInstalled = TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED in it.features.orEmpty(),
            )
        }

    /** Give the voice, the rate, and the pitch to the engine. Return the saved voice if it is missing. */
    private fun apply(t: TextToSpeech): String? {
        t.setSpeechRate(settings.rate)
        t.setPitch(settings.pitch)
        val name = settings.voice ?: run {
            // setLanguage() also selects the default voice of the language.
            t.setLanguage(locale)
            return null
        }
        val voice = runCatching { t.voices }.getOrNull()?.firstOrNull { it.name == name }
        if (voice == null || t.setVoice(voice) != TextToSpeech.SUCCESS) {
            Log.w(TAG, "tts: the voice $name is not available. Use the default voice.")
            t.setLanguage(locale)
            return name
        }
        return null
    }

    /**
     * Find which engines have Hebrew. The app opens each other engine one time, asks
     * isLanguageAvailable(he-IL), and closes it. The engines open one after the other.
     */
    private fun probeEngines() {
        val gen = generation
        val todo = engines.filter { it.usable }.map { it.name }.toMutableList()
        val result = engines.filter { !it.usable }.associate { it.name to false }.toMutableMap()
        fun publish() {
            engines = engines.map { it.copy(hebrew = result[it.name]) }
            events.onEngines(engines)
        }
        fun next() {
            val name = todo.removeFirstOrNull()
            if (name == null) {
                Log.i(TAG, "tts engines with Hebrew: " + result.entries.joinToString { "${it.key}=${it.value}" })
                return
            }
            if (name == engine && gen == generation && state != State.LOADING) {
                result[name] = state == State.READY
                publish()
                next()
                return
            }
            var probe: TextToSpeech? = null
            probe = TextToSpeech(app, { status ->
                val p = probe
                val ok = status == TextToSpeech.SUCCESS && p != null &&
                    p.isLanguageAvailable(locale) >= TextToSpeech.LANG_AVAILABLE
                p?.shutdown()
                result[name] = ok
                publish()
                next()
            }, name)
        }
        next()
    }

    /** Use new settings. A new engine makes a new TextToSpeech. Else the change applies at once. */
    fun update(next: VoiceSettings) {
        val old = settings
        settings = next.clamped()
        val t = tts
        if (old.engine != settings.engine) {
            open()
        } else if (t != null && state != State.LOADING && state != State.FAILED) {
            if (old.voice != settings.voice) {
                val missing = apply(t)
                if (missing != null) events.onVoices(engine, Voices.hebrew(readVoices(t)), missing)
            } else {
                t.setSpeechRate(settings.rate)
                t.setPitch(settings.pitch)
            }
        }
    }

    /** Read the voices again, for example after the user installs voice data in the system settings. */
    fun reload() {
        val t = tts ?: return
        if (state == State.LOADING || state == State.FAILED) return
        // The new voices go to the log again.
        loggedEngines.remove(engine ?: "")
        setup(t)
    }

    fun speak(text: String) {
        if (state != State.READY || text.isBlank()) return
        val t = tts ?: return
        val id = "subvocal-${++utterance}"
        if (t.speak(SpeechText.forSpeech(text), TextToSpeech.QUEUE_FLUSH, Bundle(), id) != TextToSpeech.SUCCESS) {
            report(id, TextToSpeech.ERROR)
        }
    }

    fun stop() {
        tts?.stop()
    }

    fun close() {
        generation++
        tts?.shutdown()
        tts = null
    }

    private fun report(utteranceId: String?, code: Int) {
        Log.e(
            TAG,
            "tts error: code=$code (${Voices.errorName(code)}), utterance=$utteranceId, " +
                "engine=$engine, voice=${settings.voice ?: "default"}",
        )
        events.onError(code)
    }

    private fun setState(s: State) {
        state = s
        events.onState(s)
    }
}
