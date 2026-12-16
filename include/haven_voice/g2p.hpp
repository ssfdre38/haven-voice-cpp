// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// ISO C++20 Clean-Room English G2P, Text Normalizer & Kokoro v1.0 Misaki IPA Tokenizer

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace haven_voice {

struct G2pEncodedResult {
    std::string ipa;
    std::vector<int64_t> tokens; // Includes BOS (0) and EOS (0)
};

// Strips RP *stage actions*, [SELFIE:...]/[SCENE:...]/[REMEMBER:...] tags, URLs, and markdown noise
// while preserving natural punctuation pauses (., !, ?, comma, dash) for expressive prosody.
std::string sanitize_spoken_text(const std::string& raw);

// Normalizes numbers, 4-digit years, decimals, units (Hz/kHz/%), and smart quotes into speakable text.
std::string normalize_english_text(const std::string& text);

// Splits long prose cleanly along sentence/clause boundaries under max_chars so Kokoro stays inside 510 tokens.
std::vector<std::string> split_sentences(const std::string& text, size_t max_chars = 240);

// Encodes an English sentence into ARPAbet phonemes (for testing/diagnostics).
std::vector<std::string> word_to_arpabet(const std::string& word);

// Encodes English text directly into Kokoro-82M v1.0 Misaki IPA string + int64 token IDs [0, ..., 0].
G2pEncodedResult encode_kokoro_tokens(const std::string& text);

} // namespace haven_voice
