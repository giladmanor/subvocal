package ai.subvocal.app

import android.app.Application
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

private const val TAG = "Subvocal"
private const val MODEL_NAME = "whisper.bin"
private const val LLM_NAME = "llm.gguf"
private const val MIN_SAMPLES = Recorder.SAMPLE_RATE * 3 / 10      // 0.3 s
private const val PARTIAL_MIN_SAMPLES = Recorder.SAMPLE_RATE         // 1 s of audio before the first partial
private const val SILENCE_PEAK = 0.01f                               // -40 dBFS
private const val PARTIAL_STEP_SAMPLES = Recorder.SAMPLE_RATE / 2    // 0.5 s of new audio for the next partial

/**
 * The longest recording that the correction can score. whisper.cpp encodes one 30-second window.
 * For a longer recording, the state keeps only the last window, so the score is not correct.
 */
private const val MAX_SCORE_SAMPLES = Recorder.SAMPLE_RATE * 30

/** The state of the screens and the logic of the push-to-talk loop, the correction, and the presets. */
class PttViewModel(app: Application) : AndroidViewModel(app) {
    enum class Phase { LOADING, NO_MODEL, LOAD_FAILED, READY, RECORDING, TRANSCRIBING, COMBINING }

    var phase by mutableStateOf(Phase.LOADING); private set
    var text by mutableStateOf(""); private set
    var partial by mutableStateOf(""); private set
    var timing by mutableStateOf(""); private set
    var notice by mutableStateOf(""); private set
    var speakerState by mutableStateOf(Speaker.State.LOADING); private set

    /** True after a tap on "Correct": the next recording is the second recording of a correction. */
    var correctionMode by mutableStateOf(false); private set

    /** The preset sentences of the presets screen. */
    var presets by mutableStateOf(emptyList<String>()); private set

    /** The state of the on-device LLM correction (v4). */
    enum class LlmState { NO_FILE, LOADING, READY, FAILED }

    var llmState by mutableStateOf(LlmState.NO_FILE); private set

    /** The LLM text of the last result, or empty. Then the screen shows [text]. */
    var corrected by mutableStateOf(""); private set

    /** True while the LLM corrects the last result. The screen shows "מתקן…". */
    var correcting by mutableStateOf(false); private set

    /** The text that the screen shows large, and that the app speaks. */
    val shownText: String get() = corrected.ifEmpty { text }

    /** "Repeat" and "Correct" need a result, and the app must not record, transcribe, or correct. */
    val canRepeat: Boolean get() = text.isNotBlank() && phase == Phase.READY && !correcting
    val canCorrect: Boolean get() = text.isNotBlank() && phase == Phase.READY && !correcting

    /** The places where the app looks for the model. deploy.sh pushes it to the first one. */
    val modelPaths: List<File> = listOfNotNull(
        app.getExternalFilesDir(null)?.let { File(it, "models/$MODEL_NAME") },
        File(app.filesDir, "models/$MODEL_NAME"),
    )

    /** The places where the app looks for the LLM file. deploy.sh --llm pushes it to the first one. */
    val llmPaths: List<File> = listOfNotNull(
        app.getExternalFilesDir(null)?.let { File(it, "models/$LLM_NAME") },
        File(app.filesDir, "models/$LLM_NAME"),
    )

    private var model: WhisperModel? = null
    private var llm: LlmModel? = null

    /** The earlier results (the shown text). The LLM uses them as context. */
    private val history = ArrayDeque<String>()

    /** True while the LLM runs (the warm-up or a correction). */
    private var llmBusy = false

    /** A new recording increments it. A correction of an old result then does not change the screen. */
    private var resultSeq = 0
    private val recorder = Recorder()
    private val voiceStore = VoiceSettingsStore(File(app.filesDir, "voice.properties"))

    /** The voice settings (engine, voice, rate, pitch). They apply to all speech of the app. */
    var voiceSettings by mutableStateOf(runCatching { voiceStore.load() }.getOrDefault(VoiceSettings())); private set

    /** The Hebrew voices of the engine in use, with their labels. */
    var voices by mutableStateOf(emptyList<VoiceItem>()); private set

    /** The installed TTS engines. */
    var engines by mutableStateOf(emptyList<EngineInfo>()); private set

    /** The package name of the engine in use, or null before the start of the engine. */
    var engine by mutableStateOf<String?>(null); private set

    /** A short message on the voice tab, for example if the saved voice is not available. */
    var voiceNotice by mutableStateOf(""); private set

    /** A short message on all screens after a TTS error. It goes away after some seconds. */
    var ttsError by mutableStateOf(""); private set

    /** The sample sentence of the voice tab. */
    var sample by mutableStateOf(VoiceSettings.DEFAULT_SAMPLE)

    private var errorJob: Job? = null

    private val speaker = Speaker(app, voiceSettings, object : Speaker.Events {
        override fun onState(state: Speaker.State) {
            viewModelScope.launch { speakerState = state }
        }

        override fun onVoices(engine: String?, voices: List<VoiceInfo>, missing: String?) {
            viewModelScope.launch { onVoicesLoaded(engine, voices, missing) }
        }

        override fun onEngines(engines: List<EngineInfo>) {
            viewModelScope.launch { this@PttViewModel.engines = engines }
        }

        override fun onError(code: Int) {
            viewModelScope.launch { showTtsError() }
        }
    })
    private val presetStore = PresetStore(File(app.filesDir, "presets.txt"))
    private val correctionLog = CorrectionLog(File(app.filesDir, "corrections.jsonl"))
    private var holding = false
    private var partialJob: Job? = null

    /** One writer for the preset file, so that two fast changes are saved in their order. */
    @OptIn(kotlinx.coroutines.ExperimentalCoroutinesApi::class)
    private val presetIo = Dispatchers.IO.limitedParallelism(1)

    /** The length of the recording in SLOT_FINAL (the first recording of a correction), or 0. */
    private var firstSamples = 0

    /** The token IDs of the text on the screen. The correction uses them as T1. */
    private var textTokens: List<Int> = emptyList()

    init {
        // The app makes the models folder. If adb makes it, the owner is "shell", and the app
        // cannot read the folder.
        modelPaths.forEach { it.parentFile?.mkdirs() }
        loadModel()
        viewModelScope.launch { presets = withContext(presetIo) { runCatching { presetStore.load() }.getOrDefault(emptyList()) } }
    }

    fun loadModel() {
        val file = modelPaths.firstOrNull { it.isFile && it.length() > 0 }
        if (file == null) {
            phase = Phase.NO_MODEL
            return
        }
        phase = Phase.LOADING
        viewModelScope.launch {
            val m = WhisperModel.load(file)
            model = m
            phase = if (m == null) Phase.LOAD_FAILED else Phase.READY
            if (m != null) Log.i(TAG, "threads: ${m.threads}")
            // Load the LLM after Whisper, so that Whisper is ready first.
            if (m != null) loadLlm()
        }
    }

    /** Load the LLM once, in the background. Without the file, the app works as before. */
    private suspend fun loadLlm() {
        if (llm != null || llmState == LlmState.LOADING) return
        val file = llmPaths.firstOrNull { it.isFile && it.length() > 0 }
        if (file == null) {
            llmState = LlmState.NO_FILE
            Log.i(TAG, "llm: no file in ${llmPaths.joinToString { it.absolutePath }}")
            return
        }
        llmState = LlmState.LOADING
        val l = LlmModel.load(file, CpuInfo.llmThreads())
        if (l == null) {
            llmState = LlmState.FAILED
            return
        }
        llm = l
        // Read the system prompt into the cache now, so that the first correction is fast.
        // A press of the talk button stops it: Whisper and the LLM must not run at the same time.
        if (phase == Phase.READY) {
            llmBusy = true
            try {
                l.warmUp()
            } finally {
                llmBusy = false
            }
        }
        llmState = LlmState.READY
    }

    /** The on-off switch of the LLM correction in the voice settings. */
    fun setLlmEnabled(on: Boolean) = storeVoice(voiceSettings.copy(llm = on))

    /** Start the recording. Return true if the recording started. */
    fun onPress(): Boolean {
        val m = model ?: return false
        if (phase != Phase.READY) return false
        speaker.stop()
        notice = ""
        if (!recorder.start()) {
            notice = "אין גישה למיקרופון."
            return false
        }
        holding = true
        partial = ""
        // Stop a correction that is in progress. Whisper and the LLM must not run at the same time.
        resultSeq++
        if (llmBusy) llm?.abort()
        // In the correction mode, the old text stays. It is T1 of the correction.
        if (!correctionMode) {
            text = ""
            corrected = ""
            timing = ""
        }
        phase = Phase.RECORDING
        m.allowPartials()
        partialJob = viewModelScope.launch { partialLoop(m) }
        return true
    }

    /** While the user holds the button, transcribe the audio so far. One partial at a time. */
    private suspend fun partialLoop(m: WhisperModel) {
        var last = 0
        while (holding && kotlin.coroutines.coroutineContext.isActive) {
            delay(200)
            val audio = recorder.snapshot()
            if (audio.size < PARTIAL_MIN_SAMPLES || audio.size - last < PARTIAL_STEP_SAMPLES) continue
            last = audio.size
            val t0 = System.nanoTime()
            val result = m.transcribe(audio, partial = true) ?: continue
            val ms = (System.nanoTime() - t0) / 1_000_000
            Log.i(TAG, "partial: audio=${sec(audio.size)} s, time=$ms ms")
            if (holding) partial = result
        }
    }

    /** Stop the recording. Return true if the recording stopped (for the haptic tick). */
    fun onRelease(): Boolean {
        val m = model ?: return false
        if (!holding) return false
        holding = false
        m.stopPartials()
        partialJob?.cancel()
        val audio = recorder.stop()
        if (audio.size < MIN_SAMPLES) {
            phase = Phase.READY
            partial = ""
            notice = "ההקלטה קצרה מדי."
            return true
        }
        if (audio.maxOf { kotlin.math.abs(it) } < SILENCE_PEAK) {
            // Whisper writes text that nobody said when it gets only silence.
            phase = Phase.READY
            partial = ""
            notice = "לא זוהה דיבור."
            Log.i(TAG, "final: audio=${sec(audio.size)} s, silence, no transcription")
            return true
        }
        if (correctionMode) {
            phase = Phase.COMBINING
            viewModelScope.launch { combine(m, audio) }
        } else {
            phase = Phase.TRANSCRIBING
            viewModelScope.launch { finalRun(m, audio) }
        }
        return true
    }

    private suspend fun finalRun(m: WhisperModel, audio: FloatArray) {
        val ctx = m.finalAudioCtx(audio.size)
        val tRelease = System.nanoTime()
        val result = m.transcribe(audio, partial = false, slot = WhisperLib.SLOT_FINAL).orEmpty()
        val ms = (System.nanoTime() - tRelease) / 1_000_000
        Log.i(TAG, "final: audio=${sec(audio.size)} s, audio_ctx=${if (ctx > 0) ctx else 1500}, time=$ms ms, threads=${m.threads}, text=$result")
        firstSamples = if (result.isBlank()) 0 else audio.size
        textTokens = m.lastTokens(WhisperLib.SLOT_FINAL)
        text = result
        corrected = ""
        partial = ""
        timing = "הקלטה ${sec(audio.size)} ש׳ · תמלול ${sec1(ms)} ש׳ · ${if (ctx > 0) "חלון קצר" else "חלון מלא"}"
        phase = Phase.READY
        if (result.isBlank()) {
            notice = "לא זוהה דיבור."
            return
        }
        val l = llm
        if (l == null || llmState != LlmState.READY || !voiceSettings.llm) {
            addHistory(result)
            speaker.speak(result)
            return
        }
        llmCorrect(l, result)
    }

    /**
     * The LLM correction of the final transcript. The raw text is on the screen at once.
     * The speech waits for the LLM (the status shows "מתקן…"), at most LlmCorrection.TIMEOUT_MS.
     * If the LLM fails or is too slow, the app speaks the raw text.
     */
    private suspend fun llmCorrect(l: LlmModel, raw: String) {
        val seq = resultSeq
        correcting = true
        llmBusy = true
        val context = history.toList()
        val run = try {
            l.correct(raw, context, LlmCorrection.TIMEOUT_MS)
        } finally {
            correcting = false
            llmBusy = false
        }
        val outcome = LlmCorrection.decide(raw, run.output)
        val reason = when {
            run.timedOut -> "timeout"
            seq != resultSeq -> "stopped"
            else -> outcome.reason
        }
        Log.i(TAG, "llm: in=${run.inputTokens} tokens, max=${run.maxTokens}, prompt=${run.promptTokens} " +
            "(new ${run.newPromptTokens}) tokens ${run.promptMs} ms, gen=${run.generatedTokens} tokens " +
            "${run.generateMs} ms, total=${run.totalMs} ms, threads=${l.threads}, result=$reason, " +
            "raw=$raw, out=${run.output?.replace("\n", "\\n")}, used=${outcome.text}")
        withContext(Dispatchers.IO) {
            correctionLog.appendLlm(raw, run.output, outcome.text, reason, context, run.totalMs,
                run.promptTokens, run.generatedTokens)
        }
        // A new recording started: the screen has a new result. Do not change it.
        if (seq != resultSeq) return
        if (outcome.changed) corrected = outcome.text
        timing += " · תיקון ${sec1(run.totalMs)} ש׳" + if (run.timedOut) " (זמן עבר)" else ""
        addHistory(outcome.text)
        speaker.speak(outcome.text)
    }

    /** The debug test of MainActivity: use [raw] as a final transcript, and correct it. */
    fun testLlm(raw: String) {
        viewModelScope.launch {
            // Wait until the LLM is ready (it loads after Whisper).
            while (llmState == LlmState.LOADING || (llmState == LlmState.NO_FILE && phase == Phase.LOADING)) delay(200)
            val l = llm
            if (phase != Phase.READY || correcting || l == null || llmState != LlmState.READY) {
                Log.i(TAG, "llm test: not ready (phase=$phase, llm=$llmState)")
                return@launch
            }
            resultSeq++
            text = raw
            corrected = ""
            textTokens = emptyList()
            firstSamples = 0
            timing = "בדיקה"
            if (voiceSettings.llm) llmCorrect(l, raw) else speaker.speak(raw)
        }
    }

    /** Keep the last results as the context of the LLM. */
    private fun addHistory(sentence: String) {
        history.addLast(sentence)
        while (history.size > LlmCorrection.HISTORY) history.removeFirst()
    }

    /**
     * The correction: combine the first recording (SLOT_FINAL, text T1) and the second recording.
     * 1. T2: the plain final run of the second recording (SLOT_LIVE).
     * 2. T2p: the second recording again, with T1 as the prompt. Only the decoder runs.
     * 3. The forced score of each different candidate against both recordings. The best wins.
     */
    private suspend fun combine(m: WhisperModel, audio: FloatArray) {
        val t1 = Correction.Transcript(text, textTokens)
        val times = LinkedHashMap<String, Long>()
        val tStart = System.nanoTime()
        var t0 = tStart
        fun lap(name: String) {
            val now = System.nanoTime()
            times[name] = (now - t0) / 1_000_000
            t0 = now
        }

        val t2text = m.transcribe(audio, partial = false, slot = WhisperLib.SLOT_LIVE).orEmpty()
        val t2 = Correction.Transcript(t2text, m.lastTokens(WhisperLib.SLOT_LIVE))
        lap("t2")
        val t2p = if (t1.tokens.isNotEmpty()) {
            m.decodeWithPrompt(WhisperLib.SLOT_LIVE, t1.tokens, audio.size)
                ?.let { (s, k) -> Correction.Transcript(s, k) } ?: Correction.Transcript("")
        } else {
            Correction.Transcript("")
        }
        lap("t2p")

        val cands = Correction.candidates(t1, t2, t2p)
        // A recording that is longer than one window has no correct score.
        val score1 = firstSamples in 1..MAX_SCORE_SAMPLES
        val score2 = audio.size <= MAX_SCORE_SAMPLES
        val scored = cands.map { c ->
            val s1 = if (score1 && cands.size > 1) m.score(WhisperLib.SLOT_FINAL, c.tokens) else null
            val s2 = if (score2 && cands.size > 1) m.score(WhisperLib.SLOT_LIVE, c.tokens) else null
            Correction.Scored(c, listOf(s1, s2))
        }
        lap("score")
        val best = Correction.select(scored)
        val total = (System.nanoTime() - tStart) / 1_000_000
        times["total"] = total

        Log.i(TAG, "correction: audio2=${sec(audio.size)} s, times=$times, t1=${t1.text}, t2=${t2.text}, t2p=${t2p.text}, " +
            "scores=${scored.map { "${it.candidate.source.label}=${it.value}" }}, selected=${best?.candidate?.source?.label}")
        val firstSec = firstSamples / Recorder.SAMPLE_RATE.toDouble()
        withContext(Dispatchers.IO) {
            correctionLog.append(t1.text, t2.text, t2p.text, best, scored, firstSec, audio.size / Recorder.SAMPLE_RATE.toDouble(), times)
        }

        partial = ""
        phase = Phase.READY
        if (best == null) {
            // No candidate: T2 is blank and T1 is blank. Keep the mode, so that the user can try again.
            notice = "לא זוהה דיבור."
            return
        }
        correctionMode = false
        text = best.candidate.text
        corrected = ""
        textTokens = best.candidate.tokens
        timing = "הקלטה ${sec(audio.size)} ש׳ · תיקון ${sec1(total)} ש׳ · נבחר ${best.candidate.source.label}"
        speaker.speak(text)
    }

    /** "Repeat": speak the last result again. */
    fun repeat() {
        if (!canRepeat) return
        notice = ""
        speaker.speak(shownText)
    }

    /** "Correct": start the correction mode, or cancel it with a second tap. */
    fun toggleCorrection() {
        if (correctionMode) {
            correctionMode = false
            return
        }
        if (!canCorrect) return
        speaker.stop()
        notice = ""
        correctionMode = true
    }

    /** Stop the speech. The training screen calls it, so that the microphone does not record the voice. */
    fun stopSpeech() = speaker.stop()

    /** True while the push-to-talk records. Then the training screen must not start. */
    val micBusy: Boolean get() = phase == Phase.RECORDING

    /** Speak a preset sentence. There is no transcription. */
    fun speakPreset(sentence: String) {
        speaker.speak(sentence)
    }

    fun addPreset(sentence: String): Boolean {
        val next = PresetStore.add(presets, sentence)
        if (next == presets) return false
        storePresets(next)
        return true
    }

    fun removePreset(index: Int) = storePresets(PresetStore.remove(presets, index))

    private fun storePresets(list: List<String>) {
        presets = list
        viewModelScope.launch(presetIo) {
            try {
                presetStore.save(list)
            } catch (e: Exception) {
                Log.w(TAG, "cannot save the presets: $e")
            }
        }
    }

    private fun onVoicesLoaded(engine: String?, list: List<VoiceInfo>, missing: String?) {
        this.engine = engine
        voices = Voices.items(list)
        if (missing != null && missing == voiceSettings.voice) {
            // The saved voice is not available. Use the default voice, and tell the user.
            voiceNotice = "הקול שנבחר כבר לא זמין. האפליקציה משתמשת בקול ברירת המחדל."
            storeVoice(voiceSettings.copy(voice = null))
        }
    }

    private fun showTtsError() {
        ttsError = "הקול לא עבד. נסו קול אחר או התקינו את נתוני הקול."
        errorJob?.cancel()
        errorJob = viewModelScope.launch {
            delay(6000)
            ttsError = ""
        }
    }

    /** Select a voice (null: the default voice of the engine), and play the sample. */
    fun selectVoice(name: String?) {
        voiceNotice = ""
        storeVoice(voiceSettings.copy(voice = name))
        playSample()
    }

    /** Select an engine. The voices of the old engine do not apply, so the voice becomes the default. */
    fun selectEngine(name: String) {
        if (name == engine && voiceSettings.engine == name) return
        voiceNotice = ""
        voices = emptyList()
        storeVoice(voiceSettings.copy(engine = name, voice = null))
    }

    /** Change the rate while the user moves the slider. [save] is true on the release. */
    fun setRate(value: Float, save: Boolean) {
        val next = voiceSettings.copy(rate = VoiceSettings.roundToStep(value))
        if (save) storeVoice(next) else voiceSettings = next
    }

    /** Change the pitch while the user moves the slider. [save] is true on the release. */
    fun setPitch(value: Float, save: Boolean) {
        val next = voiceSettings.copy(pitch = VoiceSettings.roundToStep(value))
        if (save) storeVoice(next) else voiceSettings = next
    }

    /** "איפוס": go back to the default engine, voice, rate, and pitch. */
    fun resetVoice() {
        voiceNotice = ""
        sample = VoiceSettings.DEFAULT_SAMPLE
        // The LLM switch is not a voice setting. It keeps its value.
        storeVoice(VoiceSettings(llm = voiceSettings.llm))
    }

    fun playSample() {
        speaker.speak(sample.ifBlank { VoiceSettings.DEFAULT_SAMPLE })
    }

    /** Read the voices again, for example when the user comes back from the system settings. */
    fun reloadVoices() = speaker.reload()

    private fun storeVoice(next: VoiceSettings) {
        val s = next.clamped()
        voiceSettings = s
        speaker.update(s)
        // The same single writer as the presets, so that two fast changes are saved in their order.
        viewModelScope.launch(presetIo) {
            try {
                voiceStore.save(s)
            } catch (e: Exception) {
                Log.w(TAG, "cannot save the voice settings: $e")
            }
        }
    }

    private fun sec(n: Int) = String.format(Locale.US, "%.1f", n / Recorder.SAMPLE_RATE.toDouble())
    private fun sec1(ms: Long) = String.format(Locale.US, "%.1f", ms / 1000.0)

    override fun onCleared() {
        holding = false
        recorder.stop()
        speaker.close()
        model?.close()
        llm?.close()
    }
}
