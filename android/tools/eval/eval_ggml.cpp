// Transcribe clips with whisper.cpp and the same parameters as the Android app
// (app/src/main/cpp/whisper_jni.cpp): greedy, language "he", no context, no timestamps.
//
// Usage: eval_ggml MODEL THREADS
// Each line on stdin: <raw float32 16 kHz mono file> TAB <audio_ctx> TAB <max_tokens>
// Each line on stdout: OK TAB <milliseconds> TAB <text>, or ERR TAB <code>.
// The tool uses only the CPU, like the phone.

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "whisper.h"

static void quiet(enum ggml_log_level, const char *, void *) {}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL THREADS\n", argv[0]);
        return 2;
    }
    whisper_log_set(quiet, nullptr);
    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    cparams.flash_attn = true;
    whisper_context *ctx = whisper_init_from_file_with_params(argv[1], cparams);
    if (ctx == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const int threads = std::stoi(argv[2]);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string path, ctx_s, tok_s;
        std::getline(in, path, '\t');
        std::getline(in, ctx_s, '\t');
        std::getline(in, tok_s, '\t');
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        std::vector<float> pcm(static_cast<size_t>(f.tellg()) / sizeof(float));
        f.seekg(0);
        f.read(reinterpret_cast<char *>(pcm.data()), pcm.size() * sizeof(float));

        whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        p.n_threads = threads;
        p.language = "he";
        p.translate = false;
        p.no_context = true;
        p.no_timestamps = true;
        p.single_segment = false;
        p.print_realtime = false;
        p.print_progress = false;
        p.print_timestamps = false;
        p.print_special = false;
        p.suppress_blank = true;
        p.audio_ctx = std::stoi(ctx_s);
        p.max_tokens = std::stoi(tok_s);

        auto t0 = std::chrono::steady_clock::now();
        int rc = whisper_full(ctx, p, pcm.data(), static_cast<int>(pcm.size()));
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        if (rc != 0) {
            std::cout << "ERR\t" << rc << std::endl;
            continue;
        }
        std::string text;
        for (int i = 0; i < whisper_full_n_segments(ctx); ++i) text += whisper_full_get_segment_text(ctx, i);
        for (auto &c : text) if (c == '\n' || c == '\t') c = ' ';
        std::cout << "OK\t" << ms << "\t" << text << std::endl;
    }
    whisper_free(ctx);
    return 0;
}
