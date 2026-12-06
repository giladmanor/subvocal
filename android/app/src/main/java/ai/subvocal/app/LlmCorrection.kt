package ai.subvocal.app

import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * The prompt and the clean-up of the on-device LLM correction (DictaLM 3.0 1.7B Instruct).
 * This file has no Android code, so that the unit tests can run on the laptop.
 *
 * The system prompt is the prompt of subvocal/llm.py (the Mac), plus the paragraph about a
 * sentence that does not make sense.
 */
object LlmCorrection {
    /** The longest time that the speaker waits for the LLM. Then the app speaks the raw text. */
    const val TIMEOUT_MS = 15_000L

    /** The number of earlier sentences that the LLM sees as context. */
    const val HISTORY = 3

    /** The context size of the LLM in tokens. The prompt has about 250 tokens without context. */
    const val N_CTX = 1024

    val SYSTEM_PROMPT = """
        You correct Hebrew speech-recognition transcripts for a speaker with a speech impairment.

        The recognizer sometimes writes a wrong word that sounds similar to the word the speaker said:
        for example a word that differs in one sound, or a homophone with a different spelling
        (מלך / מלח, ספה / ספא). Use the earlier sentences of the conversation as context.

        Rules:
        - Change a word only if the context makes a different, similar-sounding word clearly more likely.
        - Do not rephrase, translate, add words, or fix the style. Keep the speaker's own words.
        - Keep numbers as the recognizer wrote them.
        - If the transcript is empty or you cannot improve it, return it unchanged.
        - Return only the corrected Hebrew sentence, with no explanation.

        The text is a transcript of speech by a person with a speech impairment.
        Check whether the sentence makes sense.
        If it makes sense, return it unchanged.
        If it does not make sense, fix it to the most likely sentence that the speaker intended.
        Return only the sentence.
    """.trimIndent()

    /**
     * The fixed start of the prompt in the chat template of the model (ChatML, as in
     * chat_template.jinja of the model): the system message and the start of the user message.
     * The native code keeps it in the KV cache.
     */
    fun prefix(): String = "<|im_start|>system\n$SYSTEM_PROMPT<|im_end|>\n<|im_start|>user\n"

    /** The user message. It is the same text as _prompt() in subvocal/llm.py. */
    fun userMessage(text: String, context: List<String>): String {
        val head = if (context.isNotEmpty()) {
            "Earlier sentences (oldest first):\n" + context.joinToString("\n") { "- $it" } + "\n\n"
        } else {
            "There are no earlier sentences.\n\n"
        }
        return head + "Transcript to correct:\n$text"
    }

    /** The end of the prompt: the user message, and the start of the answer. */
    fun suffix(text: String, context: List<String>): String =
        userMessage(text, context) + "<|im_end|>\n<|im_start|>assistant\n"

    /**
     * The token limit of the answer: 2 times the tokens of the transcript, plus 16.
     * The 16 tokens leave space for a label line that the clean-up removes.
     */
    fun maxTokens(inputTokens: Int): Int = 2 * inputTokens + 16

    private val QUOTES = charArrayOf('"', '\'', '״', '׳', '“', '”', '„', '«', '»', '`', '‘', '’')

    /** Words that show that the text before a colon is a label, not part of the sentence. */
    private val LABEL_WORDS = listOf(
        "here", "corrected", "sentence", "transcript", "answer", "output",
        "הנה", "המשפט", "מתוקן", "המתוקן", "תיקון", "תשובה",
    )

    /**
     * Clean the answer of the model: remove a think block, label lines and label prefixes
     * ("Here is the corrected sentence:"), and quotes. Keep only the first sentence line.
     * Return an empty string if nothing is left.
     */
    fun clean(output: String): String {
        val noThink = output.replace(Regex("(?s)<think>.*?(</think>|$)"), "")
        for (line0 in noThink.lines()) {
            var line = line0.trim().removePrefix("- ").trim()
            if (line.isEmpty()) continue
            val colon = line.indexOf(": ")
            if (colon >= 0 && LABEL_WORDS.any { line.substring(0, colon).lowercase().contains(it) }) {
                line = line.substring(colon + 2).trim()
            } else if (line.endsWith(":") && LABEL_WORDS.any { line.lowercase().contains(it) }) {
                continue
            }
            // Remove a quote at the two ends only. A geresh inside a word (צ'יפס) stays.
            // A quote at the end is a geresh if the line did not start with a quote, and the
            // quote comes after a Hebrew letter.
            val quoted = line.first() in QUOTES
            line = line.trimStart(*QUOTES)
            if (line.isNotEmpty() && line.last() in QUOTES && (quoted || !isGereshEnd(line))) {
                line = line.dropLast(1)
            }
            line = line.trim()
            if (line.isNotEmpty()) return line
        }
        return ""
    }

    /** True if the last character is a geresh at the end of a Hebrew word (for example ג׳ורג׳). */
    private fun isGereshEnd(s: String): Boolean {
        if (s.length < 2) return false
        val last = s.last()
        val before = s[s.length - 2]
        return (last == '\'' || last == '׳') && before in 'א'..'ת'
    }

    /** The words of a text without punctuation, to compare two texts. */
    fun words(text: String): List<String> =
        text.split(Regex("\\s+")).map { w -> w.filter { it.isLetterOrDigit() } }.filter { it.isNotEmpty() }

    /** The result of one correction. [text] is the text to show and to speak. */
    data class Outcome(val text: String, val changed: Boolean, val reason: String)

    /**
     * Select the text: the corrected text, or the raw text if the model failed or gave an answer
     * that is not usable. An answer with only a change of punctuation is not a change.
     */
    fun decide(raw: String, output: String?): Outcome {
        if (output == null) return Outcome(raw, false, "failed")
        val c = clean(output)
        return when {
            c.isEmpty() -> Outcome(raw, false, "empty")
            // An answer in English, or a long answer, is not the corrected sentence.
            c.any { it in 'a'..'z' || it in 'A'..'Z' } && raw.none { it in 'a'..'z' || it in 'A'..'Z' } ->
                Outcome(raw, false, "latin")
            c.length > 2 * raw.length + 20 -> Outcome(raw, false, "too_long")
            words(c) == words(raw) -> Outcome(raw, false, "same")
            else -> Outcome(c, true, "changed")
        }
    }

    /**
     * Run [block] with a time limit. When the time ends, call [abort]: the native code then stops
     * and [block] returns. A native call does not stop on a coroutine cancel, thus the time limit
     * uses the stop flag. Return the result of [block], and true if the time ended.
     */
    suspend fun <T> withDeadline(timeoutMs: Long, abort: () -> Unit, block: suspend () -> T): Pair<T, Boolean> =
        coroutineScope {
            var late = false
            val timer = launch {
                delay(timeoutMs)
                late = true
                abort()
            }
            try {
                block() to late
            } finally {
                timer.cancel()
            }
        }
}
