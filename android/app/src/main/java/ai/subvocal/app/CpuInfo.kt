package ai.subvocal.app

object CpuInfo {
    /**
     * The number of threads for whisper.cpp: all the cores, from 2 to 8.
     *
     * Measured on the Exynos 1280 (2 Cortex-A78 + 6 Cortex-A55), encoder of the full window:
     * 2 threads 32.0 s, 4 threads 40.0 s, 8 threads 23.6 s. The slow cores help when all of
     * them run. A count between (here 4) is the worst choice.
     */
    fun whisperThreads(): Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)

    /**
     * The number of threads for the LLM (llama.cpp): the Whisper count, at most 6.
     * The app does not run Whisper and the LLM at the same time.
     *
     * Measured on the S24+ (Exynos 2400, 10 cores), the sum of 4 corrections:
     * 4 threads 5.7 s, 6 threads 4.1 s, 8 threads 5.0 s. See docs/android/v4.md.
     */
    fun llmThreads(): Int = whisperThreads().coerceAtMost(6)
}
