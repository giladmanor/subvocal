package ai.subvocal.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class TrainingCardsTest {
    private val cards = listOf("A", "B", "C", "D").map { TrainingCard(it, TrainingCard.KIND_SENTENCE, it, it) }

    private fun next(takes: Map<String, Int>, last: String?) = CardOrder.next(cards, takes, last)?.id

    @Test
    fun theFirstRunStartsAtTheTopAndContinuesAfterTheLastCard() {
        assertEquals("A", next(emptyMap(), null))
        assertEquals("B", next(mapOf("A" to 1), "A"))
        // After a restart of the app, the same data gives the same card.
        assertEquals("C", next(mapOf("A" to 1, "B" to 1), "B"))
    }

    @Test
    fun aSkippedCardComesBackAtTheEndOfTheRound() {
        // B was skipped. The order goes on to C and D, and then goes back to B.
        assertEquals("C", next(mapOf("A" to 1), "B"))
        assertEquals("B", next(mapOf("A" to 1, "C" to 1, "D" to 1), "D"))
    }

    @Test
    fun afterAllCardsTheCardsWithTheFewestTakesComeFirst() {
        val takes = mapOf("A" to 2, "B" to 1, "C" to 2, "D" to 1)
        assertEquals("B", next(takes, "A"))
        assertEquals("D", next(takes, "B"))
        assertEquals("B", next(takes, "D"))
        // The screen never runs out of cards.
        assertEquals("A", next(mapOf("A" to 3, "B" to 3, "C" to 3, "D" to 3), "D"))
    }

    @Test
    fun anUnknownLastCardStartsAtTheTop() {
        assertEquals("A", next(emptyMap(), "X"))
        assertEquals(null, CardOrder.next(emptyList(), emptyMap(), null))
    }

    @Test
    fun parseReadsTheColumnsByName() {
        val tsv = "id\tkind\ttext\tplain\nS001\tsentence\tשָׁלוֹם.\tשלום.\nP01\tword\tשִׁיר\tשיר\nbad\n"
        val list = TrainingCard.parse(tsv)
        assertEquals(2, list.size)
        assertEquals(TrainingCard("P01", "word", "שִׁיר", "שיר"), list[1])
        assertTrue(list[1].isWord)
    }

    @Test
    fun theAssetHas100SentencesAnd44WordsWithUniqueIds() {
        // The unit tests run in android/app.
        val list = TrainingCard.parse(File("src/main/assets/training-cards.tsv").readText())
        assertEquals(100, list.count { it.kind == TrainingCard.KIND_SENTENCE })
        assertEquals(44, list.count { it.kind == TrainingCard.KIND_WORD })
        assertEquals(list.size, list.map { it.id }.toSet().size)
    }
}
