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
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private const val TAG = "Subvocal"

/**
 * The training screen ("אימון"). The screen shows one card at a time, and records it at once.
 *
 * - The recording of a card stops when the VAD finds the end of the speech, at 15 s, or at a tap
 *   on "הבא". Then the app saves the take (if it has speech) and shows the next card.
 * - If a card has no speech after 15 s, the app does not save it. The card stays, the microphone
 *   stops, and the screen shows "המשך". This keeps the phone quiet when the speaker is away.
 * - "הבא" with no speech skips the card. The card comes back at the end of the round.
 *
 * See [CardOrder] for the order, and [TrainingStore] for the files.
 */
class TrainingViewModel(app: Application) : AndroidViewModel(app) {
    enum class Phase { LOADING, RECORDING, SAVING, PAUSED, ERROR }

    var phase by mutableStateOf(Phase.LOADING); private set
    var card by mutableStateOf<TrainingCard?>(null); private set
    /** A short message for the status line. */
    var message by mutableStateOf(""); private set
    /** The seconds of the current recording, for the clock on the screen. */
    var seconds by mutableStateOf(0); private set
    /** The level of the last frame, 0..1, for the level bar. */
    var level by mutableStateOf(0f); private set
    /** The count of cards with at least one take, the count of all the cards, and of all the takes. */
    var recordedCards by mutableStateOf(0); private set
    var totalCards by mutableStateOf(0); private set
    var totalTakes by mutableStateOf(0); private set

    private val recorder = Recorder()
    private val folder: File = File(app.getExternalFilesDir(null) ?: app.filesDir, "recordings")
    private val progressFile = File(app.filesDir, "training.properties")
    private var cards: List<TrainingCard> = emptyList()
    private var store: TrainingStore? = null
    private var lastDone: String? = null
    private var vad = EndOfSpeech()
    /** The count of samples that the VAD has of the current recording. */
    private var fed = 0
    private var loop: Job? = null
    /** True while the training screen shows. A save that ends after a close does not record again. */
    private var active = false

    /** Start the screen: load the cards and the index (one time), and record the next card. */
    fun open() {
        active = true
        // A recording runs, or a save runs and then records the next card.
        if (phase == Phase.RECORDING || phase == Phase.SAVING) return
        viewModelScope.launch {
            if (store == null) {
                phase = Phase.LOADING
                val loaded = withContext(Dispatchers.IO) {
                    runCatching {
                        val text = getApplication<Application>().assets.open(ASSET).bufferedReader().use { it.readText() }
                        val last = progressFile.takeIf { it.isFile }?.readText()?.trim()?.removePrefix("last=")
                        Triple(TrainingCard.parse(text), TrainingStore(folder).load(), last?.ifEmpty { null })
                    }
                }
                val (c, s, last) = loaded.getOrElse {
                    Log.e(TAG, "training: load failed", it)
                    phase = Phase.ERROR
                    message = "טעינת הכרטיסים נכשלה."
                    return@launch
                }
                cards = c
                store = s
                lastDone = last
                Log.i(TAG, "training: ${c.size} cards, ${s.all.size} takes in $folder")
            }
            updateCounts()
            if (card == null) card = CardOrder.next(cards, store!!.counts(), lastDone)
            message = ""
            record()
        }
    }

    /** Stop the recording, and do not save it. The back button and a stop of the app call it. */
    fun close() {
        active = false
        loop?.cancel()
        loop = null
        recorder.stop()
        if (phase == Phase.RECORDING) {
            phase = Phase.PAUSED
            message = ""
        }
    }

    /** "המשך": record the same card again. */
    fun resume() {
        active = true
        message = ""
        record()
    }

    /** "הבא": save the take if it has speech, and go to the next card. */
    fun next() {
        active = true
        if (phase == Phase.RECORDING) {
            finish("next")
        } else if (phase == Phase.PAUSED) {
            advance(saved = false)
        }
    }

    private fun record() {
        val c = card ?: return
        if (!active) {
            phase = Phase.PAUSED
            return
        }
        loop?.cancel()
        if (!recorder.start()) {
            phase = Phase.PAUSED
            message = "אין גישה למיקרופון. נסו שוב."
            return
        }
        vad = EndOfSpeech()
        fed = 0
        seconds = 0
        level = 0f
        phase = Phase.RECORDING
        Log.i(TAG, "training: record ${c.id}")
        loop = viewModelScope.launch {
            while (true) {
                delay(POLL_MS)
                val audio = recorder.snapshot()
                val result = vad.add(audio, fed, audio.size)
                fed = audio.size
                seconds = vad.samples / Recorder.SAMPLE_RATE
                level = vad.level
                when (result) {
                    EndOfSpeech.Result.END -> return@launch finish("silence")
                    EndOfSpeech.Result.MAX -> return@launch finish("max")
                    EndOfSpeech.Result.CONTINUE -> Unit
                }
            }
        }
    }

    /** Stop the recording. Save the take if it has speech. Then show the next card. */
    private fun finish(end: String) {
        val c = card ?: return
        // The loop can call this function. The cancel is safe: no suspension follows in the loop.
        loop?.cancel()
        loop = null
        // The recording can be some milliseconds longer than the maximum. Cut it to 15 s.
        val audio = recorder.stop().let { if (it.size > EndOfSpeech.MAX_SAMPLES) it.copyOf(EndOfSpeech.MAX_SAMPLES) else it }
        // A second tap on "הבא" during the save must not save the same audio again.
        phase = Phase.SAVING
        // The VAD did not see the last samples yet.
        vad.add(audio, fed.coerceAtMost(audio.size), audio.size)
        fed = audio.size
        level = 0f
        if (!vad.heardSpeech) {
            Log.i(TAG, "training: ${c.id} no speech ($end)")
            if (end == "next") {
                advance(saved = false)
            } else {
                phase = Phase.PAUSED
                message = "לא נשמע דיבור. לחצו \"המשך\" כדי לקרוא שוב."
            }
            return
        }
        val s = store ?: return
        viewModelScope.launch {
            val saved = withContext(Dispatchers.IO) { runCatching { s.save(c, audio, end) } }
            saved.onSuccess {
                Log.i(TAG, "training: saved ${it.file} ${it.seconds} s ($end)")
                advance(saved = true)
            }.onFailure {
                Log.e(TAG, "training: save failed", it)
                phase = Phase.PAUSED
                message = "השמירה נכשלה: ${it.message}"
            }
        }
    }

    private fun advance(saved: Boolean) {
        val c = card ?: return
        lastDone = c.id
        val last = c.id
        viewModelScope.launch(Dispatchers.IO) { runCatching { progressFile.writeText("last=$last\n") } }
        updateCounts()
        card = CardOrder.next(cards, store?.counts() ?: emptyMap(), lastDone)
        message = if (saved) "נשמר ✓" else "דילגתם על הכרטיס"
        record()
    }

    private fun updateCounts() {
        val counts = store?.counts() ?: emptyMap()
        totalCards = cards.size
        recordedCards = cards.count { (counts[it.id] ?: 0) > 0 }
        totalTakes = counts.values.sum()
    }

    override fun onCleared() {
        loop?.cancel()
        recorder.stop()
    }

    companion object {
        const val ASSET = "training-cards.tsv"
        private const val POLL_MS = 100L
    }
}
