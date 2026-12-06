package ai.subvocal.app

import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class LlmCorrectionTest {
    @get:Rule val tmp = TemporaryFolder()

    @Test
    fun thePromptIsTheChatTemplateOfTheModel() {
        // The ChatML text of chat_template.jinja of DictaLM 3.0 for a system and a user message,
        // with add_generation_prompt.
        val full = LlmCorrection.prefix() + LlmCorrection.suffix("אני רעב", emptyList())
        val expected = "<|im_start|>system\n" + LlmCorrection.SYSTEM_PROMPT + "<|im_end|>\n" +
            "<|im_start|>user\nThere are no earlier sentences.\n\nTranscript to correct:\nאני רעב<|im_end|>\n" +
            "<|im_start|>assistant\n"
        assertEquals(expected, full)
    }

    @Test
    fun thePromptHasTheNewInstructionAndTheMacRules() {
        val p = LlmCorrection.SYSTEM_PROMPT
        assertTrue(p.startsWith("You correct Hebrew speech-recognition transcripts"))
        assertTrue(p.contains("Check whether the sentence makes sense."))
        assertTrue(p.contains("If it makes sense, return it unchanged."))
        assertTrue(p.endsWith("Return only the sentence."))
        assertFalse(p.contains("\n        ")) // trimIndent removed the indent
    }

    @Test
    fun theContextIsAListOldestFirst() {
        val u = LlmCorrection.userMessage("תוסיף מלך", listOf("אני מבשל מרק.", "הוא חם."))
        assertEquals("Earlier sentences (oldest first):\n- אני מבשל מרק.\n- הוא חם.\n\nTranscript to correct:\nתוסיף מלך", u)
    }

    @Test
    fun theTokenLimitIsTwoTimesTheInputPlus16() {
        assertEquals(16, LlmCorrection.maxTokens(0))
        assertEquals(36, LlmCorrection.maxTokens(10))
    }

    @Test
    fun cleanRemovesQuotesButKeepsTheGeresh() {
        assertEquals("נזמין צ'יפס ושניצל לילדים.", LlmCorrection.clean("\"נזמין צ'יפס ושניצל לילדים.\""))
        assertEquals("הבייגלה הזה מלוח מדי", LlmCorrection.clean("'הבייגלה הזה מלוח מדי'"))
        assertEquals("ג׳ודי וג׳ורג׳", LlmCorrection.clean("ג׳ודי וג׳ורג׳"))
        assertEquals("ג'ודי וג'ורג'", LlmCorrection.clean("\"ג'ודי וג'ורג'\""))
        assertEquals("שלום", LlmCorrection.clean("  “שלום”  "))
    }

    @Test
    fun cleanRemovesLabelsAndExtraLines() {
        assertEquals("תביא לי מזלג וכפית.", LlmCorrection.clean("Here is the corrected sentence:\n\nתביא לי מזלג וכפית.\nNote: I changed one word."))
        assertEquals("נזמין צ'יפס ושניצל לילדים.", LlmCorrection.clean("כמובן, הנה המשפט המתוקן: נזמין צ'יפס ושניצל לילדים."))
        assertEquals("אני רעב", LlmCorrection.clean("<think>\nhmm\n</think>\n\nאני רעב\n"))
        assertEquals("", LlmCorrection.clean("\n \n"))
        // A colon in the sentence itself stays.
        assertEquals("נפגש ב-10:30", LlmCorrection.clean("נפגש ב-10:30"))
    }

    @Test
    fun decideUsesTheCorrection() {
        val o = LlmCorrection.decide("הביגלה הזה מלוך מדי.", "הביגלה הזה מלוח מדי.")
        assertTrue(o.changed)
        assertEquals("הביגלה הזה מלוח מדי.", o.text)
        assertEquals("changed", o.reason)
    }

    @Test
    fun decideKeepsTheRawTextForPunctuationOnly() {
        val o = LlmCorrection.decide("להתראות נדבר מחר בבוקר", "להתראות, נדבר מחר בבוקר.")
        assertFalse(o.changed)
        assertEquals("להתראות נדבר מחר בבוקר", o.text)
        assertEquals("same", o.reason)
    }

    @Test
    fun decideFallsBackToTheRawText() {
        val raw = "אני רוצה מים"
        assertEquals(LlmCorrection.Outcome(raw, false, "failed"), LlmCorrection.decide(raw, null))
        assertEquals(LlmCorrection.Outcome(raw, false, "empty"), LlmCorrection.decide(raw, "  \n"))
        assertEquals("latin", LlmCorrection.decide(raw, "I want water").reason)
        assertEquals("too_long", LlmCorrection.decide(raw, "אני רוצה מים ".repeat(10)).reason)
    }

    @Test
    fun theDeadlineCallsAbortAndTheBlockStops() = runBlocking {
        var aborted = false
        val (result, late) = LlmCorrection.withDeadline(50, { aborted = true }) {
            // Like the native code: it runs until the stop flag is set, then returns null.
            while (!aborted) delay(5)
            null as String?
        }
        assertTrue(aborted)
        assertTrue(late)
        assertEquals(null, result)
    }

    @Test
    fun aFastBlockDoesNotCallAbort() = runBlocking {
        var aborted = false
        val (result, late) = LlmCorrection.withDeadline(5_000, { aborted = true }) { "ok" }
        assertEquals("ok", result)
        assertFalse(late)
        delay(20)
        assertFalse(aborted)
    }

    @Test
    fun theLlmSwitchIsSavedAndIsOnByDefault() {
        val store = VoiceSettingsStore(File(tmp.root, "voice.properties"))
        assertTrue(store.load().llm)
        store.save(VoiceSettings(llm = false))
        assertFalse(store.load().llm)
        store.save(VoiceSettings(llm = true))
        assertTrue(store.load().llm)
    }
}
