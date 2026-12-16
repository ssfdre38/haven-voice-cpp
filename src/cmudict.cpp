// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Zero-allocation block-indexed front-coded lookup over embedded CMU Pronouncing Dictionary

#include "haven_voice/cmudict.hpp"

#include <algorithm>
#include <cstring>

namespace haven_voice {

size_t cmudict_word_count() {
    return detail::kCmuWordCount;
}

bool lookup_cmudict(std::string_view lower_word, std::vector<std::string>& out) {
    if (lower_word.empty() || lower_word.size() > 48 || detail::kCmuBlockCount == 0) {
        return false;
    }

    const uint8_t* blob = detail::kCmuDictBlob;
    const size_t blob_size = detail::kCmuBlobSize;

    // 1. Binary search over block-start words (each block starts with prefix_len == 0)
    size_t lo = 0;
    size_t hi = detail::kCmuBlockCount;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        size_t off = detail::kCmuBlockOffsets[mid];
        if (off + 2 > blob_size) return false;
        size_t slen = blob[off + 1];
        if (off + 2 + slen > blob_size) return false;
        std::string_view first_word(reinterpret_cast<const char*>(blob + off + 2), slen);
        if (first_word <= lower_word) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    if (lo == 0) return false; // lower_word is lexicographically smaller than the very first entry
    size_t block_idx = lo - 1;

    size_t pos = detail::kCmuBlockOffsets[block_idx];
    size_t block_end = (block_idx + 1 < detail::kCmuBlockCount)
        ? static_cast<size_t>(detail::kCmuBlockOffsets[block_idx + 1])
        : blob_size;

    char cur[64];
    size_t cur_len = 0;

    // 2. Linear scan inside the winning 64-entry front-coded block
    while (pos + 2 <= block_end) {
        size_t plen = blob[pos++];
        size_t slen = blob[pos++];
        if (plen > cur_len || plen + slen > sizeof(cur) || pos + slen >= block_end) {
            return false;
        }
        std::memcpy(cur + plen, blob + pos, slen);
        pos += slen;
        cur_len = plen + slen;

        size_t ph_count = blob[pos++];
        if (pos + ph_count > block_end) return false;

        std::string_view cur_sv(cur, cur_len);
        int cmp = cur_sv.compare(lower_word);
        if (cmp == 0) {
            out.reserve(out.size() + ph_count);
            for (size_t k = 0; k < ph_count; ++k) {
                uint8_t pid = blob[pos + k];
                if (pid < detail::kCmuPhoneCount) {
                    out.emplace_back(detail::kCmuPhoneTable[pid]);
                }
            }
            return true;
        }
        if (cmp > 0) {
            return false; // Passed target in sorted block
        }
        pos += ph_count;
    }

    return false;
}

} // namespace haven_voice
