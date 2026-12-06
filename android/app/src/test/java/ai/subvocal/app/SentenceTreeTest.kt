package ai.subvocal.app

import ai.subvocal.app.SentenceTree.Choices
import ai.subvocal.app.SentenceTree.Ends
import ai.subvocal.app.SentenceTree.Companion.END
import ai.subvocal.app.SentenceTree.Sentence
import ai.subvocal.app.SentenceTree.Word
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class SentenceTreeTest {
    private val example = SentenceTree(
        listOf("can i have water please", "can you help me to the toilet", "turn on the volume"),
    )

    @Test
    fun theRootShowsTheFirstWords() {
        assertEquals(Choices(emptyList(), listOf(Word("can", "can"), Word("turn", "turn"))), example.view(emptyList()))
    }

    @Test
    fun aWordWithABranchShowsTheNextWords() {
        assertEquals(Choices(listOf("can"), listOf(Word("i", "i"), Word("you", "you"))), example.view(listOf("can")))
    }

    @Test
    fun aChainWithNoBranchShowsTheFullSentence() {
        assertEquals(Sentence("can i have water please"), example.view(listOf("can", "i")))
        assertEquals(Sentence("can you help me to the toilet"), example.view(listOf("can", "you")))
        assertEquals(Sentence("turn on the volume"), example.view(listOf("turn")))
    }

    @Test
    fun anUnknownPathGivesNull() {
        assertNull(example.view(listOf("can", "we")))
        assertNull(example.view(listOf("can", END)))
        assertNull(example.view(listOf("stop")))
    }

    @Test
    fun aSentenceThatIsAPrefixOfAnotherStaysReachable() {
        val tree = SentenceTree(listOf("turn on the volume", "turn on"))
        // "turn" has one next word, but "turn on" stops in the chain, so the chain has a branch.
        assertEquals(Choices(listOf("turn"), listOf(Word("on", "on"))), tree.view(listOf("turn")))
        assertEquals(
            Choices(listOf("turn", "on"), listOf(Ends("turn on"), Word("the", "the"))),
            tree.view(listOf("turn", "on")),
        )
        assertEquals(Sentence("turn on"), tree.view(listOf("turn", "on", END)))
        assertEquals(Sentence("turn on the volume"), tree.view(listOf("turn", "on", "the")))
    }

    @Test
    fun equalSentencesGiveOneLeaf() {
        val tree = SentenceTree(listOf("Turn on", "turn on", "turn on", "turn off"))
        // The first text stays, and the case of the words does not make a new node.
        assertEquals(Choices(emptyList(), listOf(Word("turn", "Turn"))), tree.view(emptyList()))
        assertEquals(
            Choices(listOf("Turn"), listOf(Word("on", "on"), Word("off", "off"))),
            tree.view(listOf("turn")),
        )
        assertEquals(Sentence("Turn on"), tree.view(listOf("turn", "on")))
    }

    @Test
    fun extraWhitespaceIsIgnored() {
        val tree = SentenceTree(listOf("  אני   צריך\tמים ", "אני צריך עזרה", "   ", ""))
        assertEquals(Choices(emptyList(), listOf(Word("אני", "אני"))), tree.view(emptyList()))
        assertEquals(
            Choices(listOf("אני", "צריך"), listOf(Word("מים", "מים"), Word("עזרה", "עזרה"))),
            tree.view(listOf("אני", "צריך")),
        )
        assertEquals(Sentence("אני   צריך\tמים"), tree.view(listOf("אני", "צריך", "מים")))
    }

    @Test
    fun noSentencesGiveAnEmptyRoot() {
        assertEquals(Choices(emptyList(), emptyList()), SentenceTree(emptyList()).view(emptyList()))
    }
}
