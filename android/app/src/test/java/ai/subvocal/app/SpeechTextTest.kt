package ai.subvocal.app

import org.junit.Assert.assertEquals
import org.junit.Test

class SpeechTextTest {
    @Test
    fun asciiApostropheBecomesGeresh() {
        assertEquals("ג׳קט", SpeechText.forSpeech("ג'קט"))
        assertEquals("ז׳קט", SpeechText.forSpeech("ז’קט"))
        assertEquals("צ׳יפס", SpeechText.forSpeech("צ`יפס"))
    }

    @Test
    fun apostropheAfterNonHebrewStays() {
        assertEquals("it's ok", SpeechText.forSpeech("it's ok"))
    }

    @Test
    fun gereshStays() {
        assertEquals("ג׳ירפה", SpeechText.forSpeech("ג׳ירפה"))
    }
}
