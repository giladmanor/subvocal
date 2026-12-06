package ai.subvocal.app

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.time.OffsetDateTime
import java.time.temporal.ChronoUnit
import kotlin.math.roundToInt

/**
 * The recordings of the training screen, in one folder. The folder is
 * /sdcard/Android/data/ai.subvocal.app/files/recordings/ on the phone. `adb pull` can read it.
 *
 *     index.tsv         one line for each saved take (see [Take])
 *     <id>_<take>.wav   16 kHz, mono, 16-bit PCM. Example: S042_1.wav, P01_2.wav
 *
 * The store writes each file to a temporary file first, and then renames it. Thus a crash never
 * leaves a part file. The store does not delete a recording. subvocal/phone_pull.py on the Mac
 * reads this folder.
 */
class TrainingStore(val dir: File) {
    /** One saved take. [time] is the local time (ISO-8601). [end] tells why the take stopped. */
    data class Take(
        val file: String, val id: String, val kind: String, val take: Int, val seconds: Double,
        val time: String, val end: String, val text: String, val plain: String,
    )

    private val index = File(dir, INDEX)
    private val takes = mutableListOf<Take>()

    /** Read the index. Call it one time before the other functions. */
    fun load(): TrainingStore {
        takes.clear()
        if (!index.isFile) return this
        val lines = index.readLines(Charsets.UTF_8).filter { it.isNotBlank() }
        if (lines.isEmpty()) return this
        val head = lines.first().split('\t')
        for (line in lines.drop(1)) {
            val f = line.split('\t')
            if (f.size < head.size) continue
            val v = { name: String -> f[head.indexOf(name)] }
            takes += Take(
                v("file"), v("id"), v("kind"), v("take").toIntOrNull() ?: 0, v("seconds").toDoubleOrNull() ?: 0.0,
                v("time"), v("end"), v("text"), v("plain"),
            )
        }
        return this
    }

    val all: List<Take> get() = takes.toList()

    /** The count of saved takes for each card ID. */
    fun counts(): Map<String, Int> = takes.groupingBy { it.id }.eachCount()

    /**
     * Save one take of [card]: write the WAV file, and then add a line to the index.
     * [end] is "silence" (the VAD found the end), "max" (15 s), or "next" (the "הבא" button).
     */
    @Throws(IOException::class)
    fun save(card: TrainingCard, audio: FloatArray, end: String, now: OffsetDateTime = OffsetDateTime.now()): Take {
        if (!dir.isDirectory && !dir.mkdirs()) throw IOException("cannot make $dir")
        var n = takes.count { it.id == card.id } + 1
        // A file with this name can exist if the index is old. Never write over a recording.
        while (File(dir, fileName(card.id, n)).exists()) n++
        val name = fileName(card.id, n)
        writeAtomic(File(dir, name), wav(audio))
        val take = Take(
            name, card.id, card.kind, n,
            (audio.size * 1000.0 / Recorder.SAMPLE_RATE).roundToInt() / 1000.0,
            now.truncatedTo(ChronoUnit.SECONDS).toString(), end, card.text, card.plain,
        )
        takes += take
        writeAtomic(index, indexText().toByteArray(Charsets.UTF_8))
        return take
    }

    private fun indexText(): String = buildString {
        append(COLUMNS.joinToString("\t")).append('\n')
        for (t in takes) {
            val row = listOf(t.file, t.id, t.kind, t.take.toString(), t.seconds.toString(), t.time, t.end, t.text, t.plain)
            append(row.joinToString("\t") { it.replace('\t', ' ').replace('\n', ' ') }).append('\n')
        }
    }

    companion object {
        const val INDEX = "index.tsv"
        val COLUMNS = listOf("file", "id", "kind", "take", "seconds", "time", "end", "text", "plain")

        fun fileName(id: String, take: Int) = "${id}_$take.wav"

        /** Write to "<name>.tmp", and then rename it to the final name. */
        @Throws(IOException::class)
        fun writeAtomic(file: File, bytes: ByteArray) {
            val tmp = File(file.parentFile, file.name + ".tmp")
            tmp.outputStream().use { out ->
                out.write(bytes)
                out.fd.sync()
            }
            if (!tmp.renameTo(file)) {
                tmp.delete()
                throw IOException("cannot rename $tmp")
            }
        }

        /** A 16 kHz mono 16-bit PCM WAV file. */
        fun wav(audio: FloatArray, rate: Int = Recorder.SAMPLE_RATE): ByteArray {
            val data = audio.size * 2
            val head = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
                put("RIFF".toByteArray()); putInt(36 + data); put("WAVE".toByteArray())
                put("fmt ".toByteArray()); putInt(16); putShort(1); putShort(1)
                putInt(rate); putInt(rate * 2); putShort(2); putShort(16)
                put("data".toByteArray()); putInt(data)
            }
            val body = ByteBuffer.allocate(data).order(ByteOrder.LITTLE_ENDIAN)
            for (x in audio) body.putShort((x.coerceIn(-1f, 1f) * 32767f).roundToInt().toShort())
            return ByteArrayOutputStream(44 + data).apply { write(head.array()); write(body.array()) }.toByteArray()
        }
    }
}
