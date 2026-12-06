// The JNI bridge between the Kotlin class ai.subvocal.app.LlmLib and llama.cpp.
//
// This file goes into libsubvocal_llm.so, which is a different library from libsubvocal_jni.so
// (whisper.cpp). Each library has its own static copy of ggml. The link step makes all the
// symbols of the static libraries local (see CMakeLists.txt). Thus the two copies cannot clash.

#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <vector>

#include "llama.h"

#define TAG "SubvocalLLM"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, TAG, __VA_ARGS__)

namespace {

// One model, one context, one greedy sampler, and the stop flag.
// The context keeps the KV cache of the fixed prefix (the system prompt). A new request
// removes only the part after the prefix. Thus the model does not read the long system prompt
// again for each sentence.
struct Handle {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    llama_sampler *sampler = nullptr;
    llama_batch_ext *batch = nullptr;
    const llama_vocab *vocab = nullptr;
    int n_batch = 0;
    std::atomic<bool> abort{false};

    std::string prefix;          // the prefix text in the KV cache, or empty
    int n_prefix = 0;            // the number of prefix tokens in the KV cache

    // The values of the last run, for the log: prompt tokens (all), new prompt tokens (not
    // in the cache), generated tokens, prompt time in ms, generation time in ms.
    long long stats[5] = {0, 0, 0, 0, 0};
};

bool abort_cb(void *data) {
    return static_cast<Handle *>(data)->abort.load();
}

std::string from_bytes(JNIEnv *env, jbyteArray arr) {
    jsize n = env->GetArrayLength(arr);
    std::string out(static_cast<size_t>(n), '\0');
    if (n > 0) env->GetByteArrayRegion(arr, 0, n, reinterpret_cast<jbyte *>(&out[0]));
    return out;
}

jbyteArray to_bytes(JNIEnv *env, const std::string &text) {
    jbyteArray out = env->NewByteArray(static_cast<jsize>(text.size()));
    env->SetByteArrayRegion(out, 0, static_cast<jsize>(text.size()),
                            reinterpret_cast<const jbyte *>(text.data()));
    return out;
}

// Tokenize the text. The special tokens (<|im_start|>, <|im_end|>) are parsed.
// add_special adds the start token if the model wants one (Qwen3 does not).
std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &text, bool add_special) {
    int n = -llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, add_special, true);
    if (n <= 0) return {};
    std::vector<llama_token> out(static_cast<size_t>(n));
    if (llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), out.data(), n, add_special, true) < 0) {
        return {};
    }
    return out;
}

// Decode the tokens at the positions pos0, pos0 + 1, .... The logits of the last token are kept.
// A long list goes in parts of n_batch tokens. Return false on an error or a stop.
bool decode(Handle *h, const llama_token *tokens, int n, int pos0) {
    for (int start = 0; start < n; start += h->n_batch) {
        int count = std::min(h->n_batch, n - start);
        llama_batch_ext_clear(h->batch);
        for (int i = 0; i < count; ++i) {
            int idx = llama_batch_ext_add_token(h->batch, 0, tokens[start + i]);
            if (idx < 0) return false;
            llama_pos pos = pos0 + start + i;
            llama_batch_ext_set_pos(h->batch, idx, &pos);
        }
        if (start + count == n) llama_batch_ext_set_output_logits(h->batch, count - 1, true);
        int rc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, h->batch);
        if (rc != 0) {
            LOGW("decode: rc=%d (2 = stopped)", rc);
            return false;
        }
    }
    return true;
}

long long ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_ai_subvocal_app_LlmLib_nativeLoad(JNIEnv *env, jclass, jstring jpath, jint n_ctx, jint n_threads) {
    const char *path = env->GetStringUTFChars(jpath, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;  // CPU only. The app has no GPU backend.
    llama_model *model = llama_model_load_from_file(path, mp);
    env->ReleaseStringUTFChars(jpath, path);
    if (model == nullptr) {
        LOGW("cannot load the model");
        return 0;
    }

    auto *h = new Handle();
    h->model = model;
    h->vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(n_ctx);
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.abort_callback = abort_cb;
    cp.abort_callback_data = h;
    cp.no_perf = true;
    h->ctx = llama_init_from_model(model, cp);
    if (h->ctx == nullptr) {
        LOGW("cannot make the context");
        llama_model_free(model);
        delete h;
        return 0;
    }
    h->n_batch = static_cast<int>(llama_n_batch(h->ctx));
    h->batch = llama_batch_ext_init(h->ctx);

    // Greedy decoding: the same input always gives the same output.
    llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    h->sampler = llama_sampler_chain_init(sp);
    llama_sampler_chain_add(h->sampler, llama_sampler_init_greedy());

    LOGI("loaded: n_ctx=%d, n_batch=%d, threads=%d", n_ctx, h->n_batch, n_threads);
    return reinterpret_cast<jlong>(h);
}

JNIEXPORT void JNICALL
Java_ai_subvocal_app_LlmLib_nativeFree(JNIEnv *, jclass, jlong handle) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h == nullptr) return;
    if (h->batch) llama_batch_ext_free(h->batch);
    if (h->sampler) llama_sampler_free(h->sampler);
    if (h->ctx) llama_free(h->ctx);
    if (h->model) llama_model_free(h->model);
    delete h;
}

JNIEXPORT void JNICALL
Java_ai_subvocal_app_LlmLib_nativeSetAbort(JNIEnv *, jclass, jlong handle, jboolean value) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h != nullptr) h->abort.store(value == JNI_TRUE);
}

JNIEXPORT jint JNICALL
Java_ai_subvocal_app_LlmLib_nativeCountTokens(JNIEnv *env, jclass, jlong handle, jbyteArray jtext) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h == nullptr) return 0;
    return static_cast<jint>(tokenize(h->vocab, from_bytes(env, jtext), false).size());
}

// Generate the answer for the prompt prefix + suffix. Stop at the end token, at max_tokens, or
// when the stop flag is set. Return the UTF-8 bytes of the answer, or null on an error or a stop.
JNIEXPORT jbyteArray JNICALL
Java_ai_subvocal_app_LlmLib_nativeGenerate(JNIEnv *env, jclass, jlong handle, jbyteArray jprefix,
                                          jbyteArray jsuffix, jint max_tokens) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h == nullptr) return nullptr;
    for (auto &s : h->stats) s = 0;
    std::string prefix = from_bytes(env, jprefix);
    std::string suffix = from_bytes(env, jsuffix);
    llama_memory_t mem = llama_get_memory(h->ctx);
    const int n_ctx = static_cast<int>(llama_n_ctx(h->ctx));
    auto t0 = std::chrono::steady_clock::now();

    // 1. The prefix. Use the KV cache if it has the same prefix.
    int n_new = 0;
    if (h->n_prefix > 0 && h->prefix == prefix) {
        llama_memory_seq_rm(mem, 0, h->n_prefix, -1);
    } else {
        llama_memory_clear(mem, true);
        h->prefix.clear();
        h->n_prefix = 0;
        std::vector<llama_token> pt = tokenize(h->vocab, prefix, true);
        if (pt.empty() || static_cast<int>(pt.size()) >= n_ctx || !decode(h, pt.data(), static_cast<int>(pt.size()), 0)) {
            llama_memory_clear(mem, true);
            return nullptr;
        }
        h->prefix = prefix;
        h->n_prefix = static_cast<int>(pt.size());
        n_new += h->n_prefix;
    }

    // 2. The suffix (the user message and the start of the answer).
    std::vector<llama_token> st = tokenize(h->vocab, suffix, false);
    int n_prompt = h->n_prefix + static_cast<int>(st.size());
    if (st.empty() || n_prompt + max_tokens > n_ctx) {
        LOGW("the prompt is too long: %d tokens + %d new tokens > %d", n_prompt, max_tokens, n_ctx);
        return nullptr;
    }
    if (!decode(h, st.data(), static_cast<int>(st.size()), h->n_prefix)) {
        // A stop in the prefix part of the cache is not possible here, but the suffix part is
        // not complete. Remove it. The prefix stays.
        llama_memory_seq_rm(mem, 0, h->n_prefix, -1);
        return nullptr;
    }
    n_new += static_cast<int>(st.size());
    h->stats[0] = n_prompt;
    h->stats[1] = n_new;
    h->stats[3] = ms_since(t0);

    // 3. The answer, one token at a time.
    auto t1 = std::chrono::steady_clock::now();
    llama_sampler_reset(h->sampler);
    std::string out;
    int pos = n_prompt;
    int n_gen = 0;
    bool ok = true;
    for (; n_gen < max_tokens; ++n_gen) {
        if (h->abort.load()) {
            ok = false;
            break;
        }
        llama_token tok = llama_sampler_sample(h->sampler, h->ctx, -1);
        if (llama_vocab_is_eog(h->vocab, tok)) break;
        char buf[256];
        int n = llama_token_to_piece(h->vocab, tok, buf, sizeof(buf), 0, false);
        if (n > 0) out.append(buf, static_cast<size_t>(n));
        // Do not stop at a new line: the small model sometimes writes a label line first
        // ("Here is the corrected sentence:"). The clean-up in Kotlin removes it.
        if (!decode(h, &tok, 1, pos)) {
            ok = false;
            break;
        }
        ++pos;
    }
    h->stats[2] = n_gen;
    h->stats[4] = ms_since(t1);
    if (!ok) {
        llama_memory_seq_rm(mem, 0, h->n_prefix, -1);
        return nullptr;
    }
    return to_bytes(env, out);
}

// The values of the last nativeGenerate() call: prompt tokens, new prompt tokens,
// generated tokens, prompt ms, generation ms.
JNIEXPORT jlongArray JNICALL
Java_ai_subvocal_app_LlmLib_nativeLastStats(JNIEnv *env, jclass, jlong handle) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h == nullptr) return nullptr;
    jlongArray out = env->NewLongArray(5);
    env->SetLongArrayRegion(out, 0, 5, reinterpret_cast<const jlong *>(h->stats));
    return out;
}

}  // extern "C"
