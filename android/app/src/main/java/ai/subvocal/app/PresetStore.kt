package ai.subvocal.app

import java.io.File

/**
 * The preset sentences of the user. The file is in the private storage of the app, with one
 * sentence on each line (UTF-8). A sentence cannot contain a line break, so this format is safe.
 * This file has no Android code, so that the unit tests can run on the laptop.
 */
class PresetStore(private val file: File) {
    /** The sentences in the file, in their order. An empty list if the file does not exist. */
    fun load(): List<String> {
        if (!file.isFile) return emptyList()
        return file.readLines(Charsets.UTF_8).map { it.trim() }.filter { it.isNotEmpty() }
    }

    fun save(sentences: List<String>) {
        file.parentFile?.mkdirs()
        // Write a temporary file first, so that a stop of the app cannot leave half a file.
        val tmp = File(file.parentFile, file.name + ".tmp")
        tmp.writeText(sentences.joinToString("\n", postfix = if (sentences.isEmpty()) "" else "\n"), Charsets.UTF_8)
        if (!tmp.renameTo(file)) {
            file.delete()
            tmp.renameTo(file)
        }
    }

    companion object {
        /** Clean the typed text: one line, no spaces at the ends. */
        fun clean(text: String): String = text.replace(Regex("\\s+"), " ").trim()

        /** Add a sentence at the end. A blank sentence or a sentence that is in the list is not added. */
        fun add(sentences: List<String>, text: String): List<String> {
            val s = clean(text)
            if (s.isEmpty() || s in sentences) return sentences
            return sentences + s
        }

        /** Remove the sentence at this index. */
        fun remove(sentences: List<String>, index: Int): List<String> =
            if (index in sentences.indices) sentences.filterIndexed { i, _ -> i != index } else sentences
    }
}
