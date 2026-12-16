// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Pure ISO C++20 24kHz Audio DSP, Broadcast Mastering & RIFF WAV Encoder

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace haven_voice {

// Applies clean DC-blocking 55 Hz high-pass filter, gentle -18 dBFS RMS loudness leveling,
// and soft-knee tanh peak limiter (-1 dBFS ceiling) so neural voice output sounds studio-warm with zero clipping.
void apply_broadcast_mastering(std::vector<float>& pcm, int sample_rate = 24000);

// Trims excessive leading/trailing digital silence while leaving natural breath padding.
void trim_silence(std::vector<float>& pcm, int sample_rate = 24000, float threshold = 0.004f);

// Applies short raised-cosine fade-in and fade-out at buffer boundaries to eliminate splice clicks.
void apply_edge_fades(std::vector<float>& pcm, size_t fade_samples = 96);

// Encodes mono float32 PCM [-1, 1] into a complete 16-bit PCM RIFF/WAV byte buffer.
std::vector<uint8_t> encode_wav_16bit(const std::vector<float>& pcm, int sample_rate = 24000);

// Encodes mono float32 PCM [-1, 1] into raw 16-bit little-endian PCM bytes.
std::vector<uint8_t> encode_raw_pcm_16bit(const std::vector<float>& pcm);

// Writes a 16-bit RIFF/WAV file atomically.
bool write_wav_file(const std::filesystem::path& path, const std::vector<float>& pcm, int sample_rate, std::string& error);

} // namespace haven_voice
