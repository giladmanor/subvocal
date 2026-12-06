package ai.subvocal.app

/**
 * The selection logic of the correction (version 2). The user says the same sentence two times.
 * The app has three candidate texts:
 * - T1: the text of the first recording (the last result on the screen);
 * - T2: the plain text of the second recording;
 * - T2p: the text of the second recording, with T1 as the prompt of the decoder.
 *
 * whisper.cpp scores each different candidate against the two recordings (forced decoding).
 * The app selects the candidate with the best mean log probability for each token.
 * This file has no Android code, so that the unit tests can run on the laptop.
 */
object Correction {
    enum class Source(val label: String) { T2P("T2p"), T2("T2"), T1("T1") }

    /**
     * A text and its token IDs. The score uses the tokens that the model wrote, because
     * whisper.cpp cannot tokenize a Hebrew text again to the same tokens (see correct.h).
     */
    data class Transcript(val text: String, val tokens: List<Int> = emptyList())

    data class Candidate(val source: Source, val text: String, val tokens: List<Int> = emptyList())

    /** The forced score of one text against one recording. */
    data class TokenScore(val logProb: Double, val tokens: Int)

    /** A candidate and its scores: one item for each recording, or null if no score is available. */
    data class Scored(val candidate: Candidate, val scores: List<TokenScore?>) {
        /** The mean log probability for each token over all the recordings, or null. */
        val value: Double? = meanLogProb(scores)
    }

    /**
     * The different candidates, in the order of preference for a tie: T2p, T2, T1.
     * The user corrects because T1 was wrong. Thus a tie goes to a new text.
     * A blank text is not a candidate. The function replaces each sequence of spaces with one
     * space. Thus two texts that differ only in the spaces are one candidate.
     */
    fun candidates(t1: Transcript, t2: Transcript, t2p: Transcript): List<Candidate> {
        val seen = HashSet<String>()
        return listOf(Source.T2P to t2p, Source.T2 to t2, Source.T1 to t1)
            .map { (source, t) -> Candidate(source, clean(t.text), t.tokens) }
            .filter { it.text.isNotEmpty() && seen.add(it.text) }
    }

    /** The sum of the log probabilities, divided by the sum of the tokens. Null if there is no score. */
    fun meanLogProb(scores: List<TokenScore?>): Double? {
        val valid = scores.filterNotNull().filter { it.tokens > 0 }
        if (valid.isEmpty()) return null
        return valid.sumOf { it.logProb } / valid.sumOf { it.tokens }
    }

    /**
     * The best candidate: the highest value. The first candidate wins a tie. A candidate with no
     * score loses to a candidate with a score. If no candidate has a score, the first one wins.
     */
    fun select(scored: List<Scored>): Scored? {
        var best: Scored? = null
        for (s in scored) {
            val v = s.value ?: continue
            if (best == null || v > best.value!!) best = s
        }
        return best ?: scored.firstOrNull()
    }

    private fun clean(text: String): String = text.split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ")
}
