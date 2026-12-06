// The JNI bridge between the Kotlin class ai.subvocal.app.WhisperLib and whisper.cpp.

#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <string>
#include <vector>

#include "correct.h"
#include "whisper.h"

#define TAG "SubvocalJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, TAG, __VA_ARGS__)

namespace {

// One whisper context, two states, and the stop flag. A partial transcription stops when the
// flag is set.
//
// A state keeps the encoder output of its last run. The correction (version 2) scores the text
// against the encoder output of two recordings. Thus the app uses two states:
// - SLOT_LIVE: the partial runs, and the final run of the second recording of a correction.
// - SLOT_FINAL: the final run of a normal recording. It keeps the first recording of a correction.
constexpr int SLOT_LIVE = 0;
constexpr int SLOT_FINAL = 1;

struct Handle {
    whisper_context *ctx = nullptr;
    whisper_state *states[2] = {nullptr, nullptr};
    std::atomic<bool> abort{false};

    whisper_state *state(int slot) const {
        return (slot == SLOT_FINAL) ? states[SLOT_FINAL] : states[SLOT_LIVE];
    }
};

std::vector<whisper_token> to_tokens(JNIEnv *env, jintArray arr) {
    jsize n = env->GetArrayLength(arr);
    std::vector<whisper_token> out(static_cast<size_t>(n));
    if (n > 0) env->GetIntArrayRegion(arr, 0, n, reinterpret_cast<jint *>(out.data()));
    return out;
}

jintArray to_int_array(JNIEnv *env, const std::vector<whisper_token> &tokens) {
    jintArray out = env->NewIntArray(static_cast<jsize>(tokens.size()));
    if (!tokens.empty()) {
        env->SetIntArrayRegion(out, 0, static_cast<jsize>(tokens.size()),
                               reinterpret_cast<const jint *>(tokens.data()));
    }
    return out;
}

jbyteArray to_bytes(JNIEnv *env, const std::string &text) {
    jbyteArray out = env->NewByteArray(static_cast<jsize>(text.size()));
    env->SetByteArrayRegion(out, 0, static_cast<jsize>(text.size()),
                            reinterpret_cast<const jbyte *>(text.data()));
    return out;
}

bool abort_cb(void *user_data) {
    return static_cast<Handle *>(user_data)->abort.load();
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_ai_subvocal_app_WhisperLib_nativeInit(JNIEnv *env, jclass, jstring jpath) {
    const char *path = env->GetStringUTFChars(jpath, nullptr);
    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    cparams.flash_attn = true;
    whisper_context *ctx = whisper_init_from_file_with_params_no_state(path, cparams);
    env->ReleaseStringUTFChars(jpath, path);
    if (ctx == nullptr) {
        LOGW("whisper_init_from_file_with_params_no_state failed");
        return 0;
    }
    auto *h = new Handle();
    h->ctx = ctx;
    for (auto &st : h->states) {
        st = whisper_init_state(ctx);
        if (st == nullptr) {
            LOGW("whisper_init_state failed");
            for (auto &x : h->states) if (x != nullptr) whisper_free_state(x);
            whisper_free(ctx);
            delete h;
            return 0;
        }
    }
    return reinterpret_cast<jlong>(h);
}

JNIEXPORT void JNICALL
Java_ai_subvocal_app_WhisperLib_nativeFree(JNIEnv *, jclass, jlong handle) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h == nullptr) return;
    for (auto *st : h->states) whisper_free_state(st);
    whisper_free(h->ctx);
    delete h;
}

JNIEXPORT void JNICALL
Java_ai_subvocal_app_WhisperLib_nativeSetAbort(JNIEnv *, jclass, jlong handle, jboolean value) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h != nullptr) h->abort.store(value == JNI_TRUE);
}

// Transcribe 16 kHz mono float samples. Return the text as UTF-8 bytes, or null if the run
// stopped or failed. Kotlin decodes the bytes. NewStringUTF can stop the app on a bad sequence.
// audioCtx = 0 uses the full encoder window (30 s). A smaller value is faster but less accurate.
// maxTokens limits the tokens of each segment (0 = no limit). slot selects the state (see Handle).
JNIEXPORT jbyteArray JNICALL
Java_ai_subvocal_app_WhisperLib_nativeTranscribe(JNIEnv *env, jclass, jlong handle, jint slot,
                                                  jfloatArray jsamples, jint nThreads,
                                                  jint audioCtx, jint maxTokens,
                                                  jboolean abortable) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h == nullptr) return nullptr;

    jsize n = env->GetArrayLength(jsamples);
    std::vector<float> samples(n);
    env->GetFloatArrayRegion(jsamples, 0, n, samples.data());

    whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.n_threads = nThreads;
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
    p.audio_ctx = audioCtx;
    p.max_tokens = maxTokens;  // 0 = no limit
    if (abortable) {
        // A partial run does not decode again at a higher temperature after a bad result.
        p.temperature_inc = 0.0f;
        p.abort_callback = abort_cb;
        p.abort_callback_user_data = h;
    }

    whisper_state *st = h->state(slot);
    int rc = whisper_full_with_state(h->ctx, st, p, samples.data(), n);
    if (rc != 0) {
        LOGI("whisper_full returned %d (stopped or failed)", rc);
        return nullptr;
    }
    std::string text;
    int segs = whisper_full_n_segments_from_state(st);
    for (int i = 0; i < segs; ++i) {
        text += whisper_full_get_segment_text_from_state(st, i);
    }
    return to_bytes(env, text);
}

// The text tokens of the last nativeTranscribe() on the slot. The correction scores these
// tokens. It does not tokenize the text again (see correct.h).
JNIEXPORT jintArray JNICALL
Java_ai_subvocal_app_WhisperLib_nativeLastTokens(JNIEnv *env, jclass, jlong handle, jint slot) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h == nullptr) return nullptr;
    return to_int_array(env, subvocal::result_tokens(h->ctx, h->state(slot)));
}

// The UTF-8 bytes of the tokens.
JNIEXPORT jbyteArray JNICALL
Java_ai_subvocal_app_WhisperLib_nativeTokensToText(JNIEnv *env, jclass, jlong handle,
                                                    jintArray jtokens) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h == nullptr) return nullptr;
    return to_bytes(env, subvocal::tokens_to_text(h->ctx, to_tokens(env, jtokens)));
}

// Greedy decoding of the last recording of the slot, with the prompt tokens before the start
// tokens. The encoder does not run again. Return the tokens, or null if the decoder failed.
JNIEXPORT jintArray JNICALL
Java_ai_subvocal_app_WhisperLib_nativeDecodeWithPrompt(JNIEnv *env, jclass, jlong handle, jint slot,
                                                        jintArray jprompt, jint maxTokens,
                                                        jint nThreads) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h == nullptr) return nullptr;
    std::vector<whisper_token> out;
    if (!subvocal::decode_with_prompt(h->ctx, h->state(slot), to_tokens(env, jprompt), maxTokens,
                                      nThreads, &out)) {
        LOGW("decode_with_prompt failed");
        return nullptr;
    }
    return to_int_array(env, out);
}

// Forced decoding of the tokens against the last recording of the slot.
// Return {sum of the log probabilities, number of tokens}, or null if the decoder failed.
JNIEXPORT jdoubleArray JNICALL
Java_ai_subvocal_app_WhisperLib_nativeScore(JNIEnv *env, jclass, jlong handle, jint slot,
                                             jintArray jtokens, jint nThreads) {
    auto *h = reinterpret_cast<Handle *>(handle);
    if (h == nullptr) return nullptr;
    double sum = 0.0;
    int n = 0;
    if (!subvocal::score_tokens(h->ctx, h->state(slot), to_tokens(env, jtokens), nThreads, &sum, &n)) {
        return nullptr;
    }
    jdouble values[2] = {sum, static_cast<jdouble>(n)};
    jdoubleArray out = env->NewDoubleArray(2);
    env->SetDoubleArrayRegion(out, 0, 2, values);
    return out;
}

JNIEXPORT jstring JNICALL
Java_ai_subvocal_app_WhisperLib_nativeSystemInfo(JNIEnv *env, jclass) {
    return env->NewStringUTF(whisper_print_system_info());
}

}  // extern "C"
