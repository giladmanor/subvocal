// Run the correction of the Android app (version 2) on pairs of clips, on the laptop.
// It uses the same code as the app (app/src/main/cpp/correct.cpp) and the same whisper.cpp
// parameters as app/src/main/cpp/whisper_jni.cpp.
//
// Usage: eval_correct MODEL THREADS
// Each line on stdin: <r1.f32> TAB <ctx1> TAB <tok1> TAB <r2.f32> TAB <ctx2> TAB <tok2>
//   (raw float32 16 kHz mono files; ctx = audio_ctx, tok = max_tokens, as in the app)
// Each line on stdout, TAB-separated fields:
//   OK, ms_t1, ms_t2, ms_t2p, T1, T2, T2p, then for each candidate (T1, T2, T2p):
//   sum1, n1, ms1, sum2, n2, ms2  (forced log probability against recording 1 and recording 2)
// Or: ERR TAB <reason>.
// The tool uses only the CPU, like the phone.

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "correct.h"
#include "whisper.h"

static void quiet(enum ggml_log_level level, const char *text, void *) {
    // Show only the sizes of the buffers, so that we know the memory of a state.
    if (level == GGML_LOG_LEVEL_INFO && std::string(text).find("buffer") != std::string::npos) {
        std::fputs(text, stderr);
    }
}

using Clock = std::chrono::steady_clock;

static long ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
}

static std::vector<float> read_f32(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    std::vector<float> pcm(static_cast<size_t>(f.tellg()) / sizeof(float));
    f.seekg(0);
    f.read(reinterpret_cast<char *>(pcm.data()), pcm.size() * sizeof(float));
    return pcm;
}

static std::string clean(std::string s) {
    for (auto &c : s) if (c == '\n' || c == '\t') c = ' ';
    size_t a = s.find_first_not_of(' ');
    size_t b = s.find_last_not_of(' ');
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// The same parameters as the final run of the app.
static bool transcribe(whisper_context *ctx, whisper_state *st, const std::vector<float> &pcm,
                       int threads, int audio_ctx, int max_tokens, std::string *text,
                       std::vector<whisper_token> *tokens) {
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
    p.audio_ctx = audio_ctx;
    p.max_tokens = max_tokens;
    if (whisper_full_with_state(ctx, st, p, pcm.data(), static_cast<int>(pcm.size())) != 0) return false;
    text->clear();
    for (int i = 0; i < whisper_full_n_segments_from_state(st); ++i) {
        *text += whisper_full_get_segment_text_from_state(st, i);
    }
    *text = clean(*text);
    *tokens = subvocal::result_tokens(ctx, st);
    return true;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL THREADS\n", argv[0]);
        return 2;
    }
    whisper_log_set(quiet, nullptr);
    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    cparams.flash_attn = true;
    whisper_context *ctx = whisper_init_from_file_with_params_no_state(argv[1], cparams);
    if (ctx == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    // Two states, as in the app: one for the first recording, one for the second recording.
    whisper_state *s1 = whisper_init_state(ctx);
    whisper_state *s2 = whisper_init_state(ctx);
    const int threads = std::stoi(argv[2]);

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string f[6];
        for (auto &x : f) std::getline(in, x, '\t');
        std::vector<float> r1 = read_f32(f[0]);
        std::vector<float> r2 = read_f32(f[3]);
        std::string t1, t2, t2p;
        std::vector<whisper_token> k1, k2, k2p;

        auto t0 = Clock::now();
        if (!transcribe(ctx, s1, r1, threads, std::stoi(f[1]), std::stoi(f[2]), &t1, &k1)) {
            std::cout << "ERR\tt1" << std::endl;
            continue;
        }
        long ms_t1 = ms_since(t0);
        t0 = Clock::now();
        if (!transcribe(ctx, s2, r2, threads, std::stoi(f[4]), std::stoi(f[5]), &t2, &k2)) {
            std::cout << "ERR\tt2" << std::endl;
            continue;
        }
        long ms_t2 = ms_since(t0);
        t0 = Clock::now();
        if (!subvocal::decode_with_prompt(ctx, s2, k1, std::stoi(f[5]), threads, &k2p)) {
            std::cout << "ERR\tt2p" << std::endl;
            continue;
        }
        t2p = clean(subvocal::tokens_to_text(ctx, k2p));
        long ms_t2p = ms_since(t0);

        std::ostringstream out;
        out << "OK\t" << ms_t1 << "\t" << ms_t2 << "\t" << ms_t2p << "\t" << t1 << "\t" << t2 << "\t" << t2p;
        for (const std::vector<whisper_token> *c : {&k1, &k2, &k2p}) {
            for (whisper_state *st : {s1, s2}) {
                double sum = 0.0;
                int n = 0;
                t0 = Clock::now();
                bool ok = !c->empty() && subvocal::score_tokens(ctx, st, *c, threads, &sum, &n);
                out << "\t" << (ok ? sum : 0.0) << "\t" << (ok ? n : 0) << "\t" << ms_since(t0);
            }
        }
        std::cout << out.str() << std::endl;
    }
    whisper_free_state(s1);
    whisper_free_state(s2);
    whisper_free(ctx);
    return 0;
}
