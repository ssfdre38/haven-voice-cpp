// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Embedded Front-Coded CMU Pronouncing Dictionary (124,911 English words, BSD-2-Clause)

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace haven_voice {

namespace detail {
extern const size_t kCmuWordCount;
extern const size_t kCmuBlockSize;
extern const size_t kCmuBlockCount;
extern const size_t kCmuPhoneCount;
extern const size_t kCmuBlobSize;
extern const char* const kCmuPhoneTable[];
extern const uint32_t kCmuBlockOffsets[];
extern const uint8_t kCmuDictBlob[];
} // namespace detail

/// Zero-heap, O(log(N/64) + 64) lookup in the embedded 124,911-word CMU Pronouncing Dictionary.
/// Input must be lowercase ASCII (a-z and apostrophe). Appends stressed ARPAbet phones into `out`.
bool lookup_cmudict(std::string_view lower_word, std::vector<std::string>& out);

/// Returns total number of words in the embedded CMU Pronouncing Dictionary.
size_t cmudict_word_count();

} // namespace haven_voice
