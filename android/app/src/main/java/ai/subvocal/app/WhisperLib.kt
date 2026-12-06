package ai.subvocal.app

/** The native functions in app/src/main/cpp/whisper_jni.cpp. */
object WhisperLib {
    init {
        System.loadLibrary("subvocal_jni")
    }

    /** The state for the partial runs and for the second recording of a correction. */
    const val SLOT_LIVE = 0

    /** The state for the final run of a normal recording (the first recording of a correction). */
    const val SLOT_FINAL = 1

    @JvmStatic external fun nativeInit(path: String): Long
    @JvmStatic external fun nativeFree(handle: Long)
    @JvmStatic external fun nativeSetAbort(handle: Long, value: Boolean)
    @JvmStatic external fun nativeTranscribe(
        handle: Long, slot: Int, samples: FloatArray, nThreads: Int, audioCtx: Int, maxTokens: Int,
        abortable: Boolean,
    ): ByteArray?
    @JvmStatic external fun nativeLastTokens(handle: Long, slot: Int): IntArray?
    @JvmStatic external fun nativeTokensToText(handle: Long, tokens: IntArray): ByteArray?
    @JvmStatic external fun nativeDecodeWithPrompt(
        handle: Long, slot: Int, prompt: IntArray, maxTokens: Int, nThreads: Int,
    ): IntArray?
    @JvmStatic external fun nativeScore(handle: Long, slot: Int, tokens: IntArray, nThreads: Int): DoubleArray?
    @JvmStatic external fun nativeSystemInfo(): String
}
