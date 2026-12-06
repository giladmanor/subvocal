// The decoder steps of the correction (version 2). The app and the laptop tool
// android/tools/eval/eval_correct.cpp use this code.
//
// All functions use a state that whisper_full_with_state() has already encoded. The state keeps
// the encoder output (the cross-attention cache) and the window (audio_ctx) of that run. Thus the
// functions run only the decoder, which is much faster than the encoder.
//
// The functions use token IDs, not text. whisper_tokenize() does a greedy match on the
// vocabulary. For Hebrew it can cut a UTF-8 character into two tokens. Such a sequence is not
// the sequence that the model writes, and its score is very low. Thus the app keeps the tokens
// of each transcript.

#pragma once

#include <string>
#include <vector>

#include "whisper.h"

namespace subvocal {

// The text tokens (no special tokens) of the last whisper_full_with_state() run on the state.
std::vector<whisper_token> result_tokens(whisper_context *ctx, whisper_state *state);

// The text of the tokens. The bytes of the tokens together make the UTF-8 text.
std::string tokens_to_text(whisper_context *ctx, const std::vector<whisper_token> &tokens);

// Greedy decoding with prompt tokens (the "initial prompt" of Whisper). The prompt goes after
// the <|startofprev|> token. The rules are near to whisper_full(): language "he", no timestamps,
// a blank or an end token is not permitted as the first token, and max_tokens stops a repeat.
// Returns false if the decoder fails.
bool decode_with_prompt(whisper_context *ctx, whisper_state *state,
                        const std::vector<whisper_token> &prompt, int max_tokens, int n_threads,
                        std::vector<whisper_token> *out);

// Forced decoding: the log probability of tokens + <|endoftext|> after the start tokens
// (<|startoftranscript|> <|he|> <|transcribe|> <|notimestamps|>). The probability uses only the
// text tokens and the end token, because whisper_full() also suppresses the other tokens.
// *sum gets the sum of the log probabilities, and *n_tokens gets the count (with the end token).
// Returns false if the decoder fails or there are no tokens.
bool score_tokens(whisper_context *ctx, whisper_state *state,
                  const std::vector<whisper_token> &tokens, int n_threads, double *sum,
                  int *n_tokens);

}  // namespace subvocal
