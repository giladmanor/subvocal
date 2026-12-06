package ai.subvocal.app

import ai.subvocal.app.Correction.Candidate
import ai.subvocal.app.Correction.Scored
import ai.subvocal.app.Correction.Source
import ai.subvocal.app.Correction.TokenScore
import ai.subvocal.app.Correction.Transcript
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class CorrectionTest {
    @Test
    fun candidatesKeepOrderAndRemoveRepeats() {
        val c = Correction.candidates(
            t1 = Transcript("שלום לך", listOf(1, 2)),
            t2 = Transcript(" שלום  לך ", listOf(3, 4)),
            t2p = Transcript("שלום לכם", listOf(5, 6)),
        )
        assertEquals(listOf(Source.T2P, Source.T2), c.map { it.source })
        assertEquals(listOf("שלום לכם", "שלום לך"), c.map { it.text })
        // Each candidate keeps the tokens of its own transcript.
        assertEquals(listOf(listOf(5, 6), listOf(3, 4)), c.map { it.tokens })
    }

    @Test
    fun blankCandidatesAreSkipped() {
        val c = Correction.candidates(Transcript("שלום", listOf(7)), Transcript(""), Transcript("  "))
        assertEquals(listOf(Candidate(Source.T1, "שלום", listOf(7))), c)
    }

    @Test
    fun meanUsesAllTokensOfBothRecordings() {
        // (-2 - 4) / (2 + 4) = -1
        assertEquals(-1.0, Correction.meanLogProb(listOf(TokenScore(-2.0, 2), TokenScore(-4.0, 4)))!!, 1e-9)
        // A missing score counts as no data, not as zero.
        assertEquals(-0.5, Correction.meanLogProb(listOf(null, TokenScore(-2.0, 4)))!!, 1e-9)
        assertNull(Correction.meanLogProb(listOf(null, TokenScore(0.0, 0))))
    }

    @Test
    fun selectTakesTheBestMean() {
        val a = Scored(Candidate(Source.T2P, "א"), listOf(TokenScore(-6.0, 3), TokenScore(-6.0, 3)))  // -2
        val b = Scored(Candidate(Source.T2, "ב"), listOf(TokenScore(-2.0, 4), TokenScore(-2.0, 4)))   // -0.5
        val c = Scored(Candidate(Source.T1, "ג"), listOf(TokenScore(-3.0, 3), TokenScore(-3.0, 3)))   // -1
        assertEquals(b, Correction.select(listOf(a, b, c)))
    }

    @Test
    fun aShortTextDoesNotWinOnlyBecauseItIsShort() {
        // The total of the short text is higher, but its mean for each token is lower.
        val short = Scored(Candidate(Source.T2, "א"), listOf(TokenScore(-3.0, 2), TokenScore(-3.0, 2)))      // -1.5
        val long = Scored(Candidate(Source.T1, "א ב ג"), listOf(TokenScore(-4.0, 8), TokenScore(-4.0, 8))) // -0.5
        assertEquals(long, Correction.select(listOf(short, long)))
    }

    @Test
    fun theFirstCandidateWinsATie() {
        val a = Scored(Candidate(Source.T2P, "א"), listOf(TokenScore(-1.0, 1), null))
        val b = Scored(Candidate(Source.T1, "ב"), listOf(TokenScore(-1.0, 1), null))
        assertEquals(a, Correction.select(listOf(a, b)))
    }

    @Test
    fun aCandidateWithNoScoreLoses() {
        val a = Scored(Candidate(Source.T2P, "א"), listOf(null, null))
        val b = Scored(Candidate(Source.T2, "ב"), listOf(TokenScore(-9.0, 1), null))
        assertEquals(b, Correction.select(listOf(a, b)))
    }

    @Test
    fun withNoScoresTheFirstCandidateWins() {
        val a = Scored(Candidate(Source.T2, "א"), listOf(null, null))
        assertEquals(a, Correction.select(listOf(a)))
        assertNull(Correction.select(emptyList()))
    }
}
