package ai.subvocal.app

/** Text changes before the text goes to the Hebrew voice. */
object SpeechText {
    private val GERESH = Regex("(?<=[\\u05d0-\\u05ea])['\\u2019`\\u05f3]")

    /**
     * The transcription model writes ג'קט with an ASCII apostrophe. A Hebrew voice can read
     * the apostrophe as a separate sign. With the Hebrew geresh (U+05F3) it reads ג׳, ז׳,
     * and צ׳ correctly. This is the same rule as for_speech() in subvocal/trial.py.
     */
    fun forSpeech(text: String): String = GERESH.replace(text, "׳")
}
