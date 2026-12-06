package ai.subvocal.app

import java.util.Locale

/**
 * A tree of words (a trie) from the preset sentences. Sentences that have the same words at the
 * start share the same nodes. The presets screen uses this tree to let the user select a
 * sentence word by word. This file has no Android code, so that the unit tests can run on the laptop.
 *
 * A path is a list of keys from the root. A key is the word in lower case (see [key]), or [END]
 * for the sentence that stops at the node.
 */
class SentenceTree(sentences: List<String>) {

    /** What the screen shows for a path. */
    sealed interface View

    /** A list of options. [words] are the words that the user selected, as the user wrote them. */
    data class Choices(val words: List<String>, val options: List<Option>) : View

    /** One full sentence, as the user wrote it. */
    data class Sentence(val text: String) : View

    sealed interface Option { val key: String }

    /** A next word. [label] is the word as the user wrote it. */
    data class Word(override val key: String, val label: String) : Option

    /** A full sentence that stops at this node, while longer sentences continue. */
    data class Ends(val text: String) : Option { override val key: String get() = END }

    private class Node(val word: String) {
        val children = LinkedHashMap<String, Node>()
        /** The sentence that stops at this node, or null. */
        var sentence: String? = null
    }

    private val root = Node("")

    init {
        for (raw in sentences) {
            val text = raw.trim()
            val words = split(text)
            if (words.isEmpty()) continue
            var node = root
            for (w in words) node = node.children.getOrPut(key(w)) { Node(w) }
            // Two equal sentences give one node. The first sentence stays.
            if (node.sentence == null) node.sentence = text
        }
    }

    /** The view for this path, or null if the path is not in the tree. The empty path is the root. */
    fun view(path: List<String>): View? {
        var node = root
        val words = ArrayList<String>()
        for ((i, k) in path.withIndex()) {
            if (k == END) {
                // END must be the last key, and a sentence must stop at the node.
                if (i != path.lastIndex) return null
                return node.sentence?.let { Sentence(it) }
            }
            node = node.children[k] ?: return null
            words.add(node.word)
        }
        if (node !== root) chainEnd(node)?.let { return Sentence(it) }
        val options = ArrayList<Option>()
        node.sentence?.let { options.add(Ends(it)) }
        for ((k, child) in node.children) options.add(Word(k, child.word))
        return Choices(words, options)
    }

    /** The sentence at the end, if the part below this node has no branch. Else null. */
    private fun chainEnd(start: Node): String? {
        var node = start
        while (true) {
            if (node.children.isEmpty()) return node.sentence
            // A sentence that stops here while a longer one continues is a branch.
            if (node.children.size > 1 || node.sentence != null) return null
            node = node.children.values.first()
        }
    }

    companion object {
        /** The key of the sentence that stops at a node. A word cannot contain this character. */
        const val END = "\u0000"

        /** The words of a sentence. Any whitespace divides two words. */
        fun split(text: String): List<String> = text.split(Regex("\\s+")).filter { it.isNotEmpty() }

        /** The key of a word. Hebrew has no case. Latin letters agree without the case. */
        fun key(word: String): String = word.lowercase(Locale.ROOT)
    }
}
