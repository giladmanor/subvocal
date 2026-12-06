package ai.subvocal.app

/**
 * One card of the training screen ("אימון"). The IDs are the IDs of the Mac corpus: "S042" is a
 * sentence of prompts/sentences.tsv, and "P01" is a word of prompts/probe.tsv.
 * [text] has niqqud. [plain] has no niqqud.
 */
data class TrainingCard(val id: String, val kind: String, val text: String, val plain: String) {
    val isWord: Boolean get() = kind == KIND_WORD

    companion object {
        const val KIND_SENTENCE = "sentence"
        const val KIND_WORD = "word"

        /** The carrier phrase of a word card, as on the Mac recorder (CARRIER_NIQQUD in record.py). */
        const val CARRIER = "הַמִּילָּה הִיא"

        /**
         * Read the asset training-cards.tsv (subvocal/phone_cards.py writes it). The first line is
         * the header: id, kind, text, plain. The function skips a line with too few columns.
         */
        fun parse(tsv: String): List<TrainingCard> {
            val lines = tsv.lines().filter { it.isNotBlank() }
            if (lines.isEmpty()) return emptyList()
            val head = lines.first().split('\t')
            val col = { name: String -> head.indexOf(name) }
            val (id, kind, text, plain) = listOf(col("id"), col("kind"), col("text"), col("plain"))
            require(id >= 0 && kind >= 0 && text >= 0 && plain >= 0) { "bad header: ${lines.first()}" }
            return lines.drop(1).mapNotNull { line ->
                val f = line.split('\t')
                if (f.size < head.size) null else TrainingCard(f[id], f[kind], f[text], f[plain])
            }
        }
    }
}

/** The order of the cards on the training screen. */
object CardOrder {
    /**
     * The next card to show.
     *
     * The app shows a card with the fewest takes. Between these cards, it takes the first card
     * after [lastDone] in the list order, and it goes back to the start of the list after the
     * end. [lastDone] is the last card that the speaker saved or skipped with "הבא". Thus the
     * screen continues where the speaker stopped. A skipped card comes back at the end of the
     * round. After all the cards have a take, the next round starts. The screen never runs out
     * of cards.
     */
    fun next(cards: List<TrainingCard>, takes: Map<String, Int>, lastDone: String?): TrainingCard? {
        if (cards.isEmpty()) return null
        val fewest = cards.minOf { takes[it.id] ?: 0 }
        val start = cards.indexOfFirst { it.id == lastDone } + 1 // 0 if lastDone is null or unknown
        for (i in cards.indices) {
            val card = cards[(start + i) % cards.size]
            if ((takes[card.id] ?: 0) == fewest) return card
        }
        return null // not possible: one card always has the fewest takes
    }
}
