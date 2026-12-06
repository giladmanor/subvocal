// The decoder steps of the correction. See correct.h.

#include "correct.h"

#include <algorithm>
#include <cmath>

namespace subvocal {
namespace {

// The start tokens of a transcription in Hebrew with no timestamps.
std::vector<whisper_token> start_tokens(whisper_context *ctx) {
    return {
        whisper_token_sot(ctx),
        whisper_token_lang(ctx, whisper_lang_id("he")),
        whisper_token_transcribe(ctx),
        whisper_token_not(ctx),
    };
}

// The logits of the last token of the last decoder call.
const float *last_logits(whisper_context *ctx, whisper_state *state, int n_tokens) {
    return whisper_get_logits_from_state(state) +
           static_cast<size_t>(n_tokens - 1) * whisper_n_vocab(ctx);
}

// log(sum(exp(logits))) over the text tokens and the end token (ids 0 to eot).
double log_sum_exp(const float *logits, whisper_token eot) {
    float max = logits[0];
    for (int i = 1; i <= eot; ++i) max = std::max(max, logits[i]);
    double sum = 0.0;
    for (int i = 0; i <= eot; ++i) sum += std::exp(static_cast<double>(logits[i] - max));
    return max + std::log(sum);
}

}  // namespace

std::vector<whisper_token> result_tokens(whisper_context *ctx, whisper_state *state) {
    const whisper_token eot = whisper_token_eot(ctx);
    std::vector<whisper_token> out;
    for (int s = 0; s < whisper_full_n_segments_from_state(state); ++s) {
        for (int i = 0; i < whisper_full_n_tokens_from_state(state, s); ++i) {
            whisper_token t = whisper_full_get_token_id_from_state(state, s, i);
            if (t < eot) out.push_back(t);
        }
    }
    return out;
}

std::string tokens_to_text(whisper_context *ctx, const std::vector<whisper_token> &tokens) {
    std::string text;
    for (whisper_token t : tokens) text += whisper_token_to_str(ctx, t);
    return text;
}

bool decode_with_prompt(whisper_context *ctx, whisper_state *state,
                        const std::vector<whisper_token> &prompt, int max_tokens, int n_threads,
                        std::vector<whisper_token> *out) {
    const whisper_token eot = whisper_token_eot(ctx);
    const int n_text_ctx = whisper_n_text_ctx(ctx);
    // whisper_full() uses at most half of the text context for the prompt.
    const int max_prompt = n_text_ctx / 2 - 1;
    const int skip = std::max(0, static_cast<int>(prompt.size()) - max_prompt);

    std::vector<whisper_token> tokens;
    tokens.push_back(whisper_token_prev(ctx));
    tokens.insert(tokens.end(), prompt.begin() + skip, prompt.end());
    for (whisper_token t : start_tokens(ctx)) tokens.push_back(t);

    if (max_tokens <= 0) max_tokens = 128;
    max_tokens = std::min(max_tokens, n_text_ctx - static_cast<int>(tokens.size()) - 1);

    std::vector<whisper_token> blank(4);
    int n_blank = whisper_tokenize(ctx, " ", blank.data(), static_cast<int>(blank.size()));
    const whisper_token blank_id = (n_blank == 1) ? blank[0] : -1;

    int n_batch = static_cast<int>(tokens.size());
    if (whisper_decode_with_state(ctx, state, tokens.data(), n_batch, 0, n_threads) != 0) return false;
    int n_past = n_batch;

    out->clear();
    for (int i = 0; i < max_tokens; ++i) {
        const float *logits = last_logits(ctx, state, n_batch);
        whisper_token best = -1;
        float best_logit = -INFINITY;
        for (whisper_token t = 0; t <= eot; ++t) {
            // The first token cannot be a blank or the end (suppress_blank of whisper_full).
            if (i == 0 && (t == eot || t == blank_id)) continue;
            if (logits[t] > best_logit) {
                best_logit = logits[t];
                best = t;
            }
        }
        if (best < 0 || best == eot) break;
        out->push_back(best);
        n_batch = 1;
        if (whisper_decode_with_state(ctx, state, &best, 1, n_past, n_threads) != 0) return false;
        n_past += 1;
    }
    return true;
}

bool score_tokens(whisper_context *ctx, whisper_state *state,
                  const std::vector<whisper_token> &tokens, int n_threads, double *sum,
                  int *n_tokens) {
    const whisper_token eot = whisper_token_eot(ctx);
    if (tokens.empty()) return false;
    std::vector<whisper_token> target = tokens;
    target.push_back(eot);

    std::vector<whisper_token> prefix = start_tokens(ctx);
    const int n_prefix = static_cast<int>(prefix.size());
    if (n_prefix + static_cast<int>(target.size()) >= whisper_n_text_ctx(ctx)) return false;
    if (whisper_decode_with_state(ctx, state, prefix.data(), n_prefix, 0, n_threads) != 0) return false;

    double total = 0.0;
    int n_batch = n_prefix;
    for (size_t i = 0; i < target.size(); ++i) {
        const whisper_token t = target[i];
        if (t < 0 || t > eot) return false;
        const float *logits = last_logits(ctx, state, n_batch);
        total += logits[t] - log_sum_exp(logits, eot);
        if (t == eot) break;
        // The public decoder call gives only the logits of the last token. Thus we give one
        // token in each call. The cache keeps the earlier tokens.
        n_batch = 1;
        if (whisper_decode_with_state(ctx, state, &target[i], 1, n_prefix + static_cast<int>(i),
                                      n_threads) != 0) {
            return false;
        }
    }
    *sum = total;
    *n_tokens = static_cast<int>(target.size());
    return true;
}

}  // namespace subvocal
