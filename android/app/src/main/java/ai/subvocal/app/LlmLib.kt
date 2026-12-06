package ai.subvocal.app

/**
 * The native functions in app/src/main/cpp/llm_jni.cpp (llama.cpp).
 * The library is separate from the whisper library. See CMakeLists.txt for the reason.
 */
object LlmLib {
    init {
        System.loadLibrary("subvocal_llm")
    }

    @JvmStatic external fun nativeLoad(path: String, nCtx: Int, nThreads: Int): Long
    @JvmStatic external fun nativeFree(handle: Long)
    @JvmStatic external fun nativeSetAbort(handle: Long, value: Boolean)
    @JvmStatic external fun nativeCountTokens(handle: Long, text: ByteArray): Int
    @JvmStatic external fun nativeGenerate(handle: Long, prefix: ByteArray, suffix: ByteArray, maxTokens: Int): ByteArray?
    @JvmStatic external fun nativeLastStats(handle: Long): LongArray?
}
