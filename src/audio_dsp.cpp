// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Pure ISO C++20 24kHz Audio DSP, Broadcast Mastering & RIFF WAV Encoder

#include "haven_voice/audio_dsp.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace haven_voice {

namespace {

void push_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

void push_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}

} // namespace

void trim_silence(std::vector<float>& pcm, int sample_rate, float threshold) {
    if (pcm.empty()) return;
    size_t first = 0;
    while (first < pcm.size() && std::fabs(pcm[first]) < threshold) first++;
    if (first == pcm.size()) return;

    size_t last = pcm.size() - 1;
    while (last > first && std::fabs(pcm[last]) < threshold) last--;

    const size_t pad = static_cast<size_t>(sample_rate / 40); // 25ms natural breath padding
    size_t start = (first > pad) ? (first - pad) : 0;
    size_t end = std::min(pcm.size(), last + 1 + pad);
    if (start > 0 || end < pcm.size()) {
        std::vector<float> sliced(pcm.begin() + static_cast<std::ptrdiff_t>(start),
                                  pcm.begin() + static_cast<std::ptrdiff_t>(end));
        pcm.swap(sliced);
    }
}

void apply_broadcast_mastering(std::vector<float>& pcm, int sample_rate) {
    if (pcm.size() < 8) return;

    // 1. Clean 1st-order DC-blocking / 55 Hz high-pass filter (removes rumble & DC offset)
    constexpr float kPi = 3.14159265358979323846f;
    const float rc = 1.0f / (2.0f * kPi * 55.0f);
    const float dt = 1.0f / static_cast<float>(sample_rate);
    const float alpha = rc / (rc + dt);

    float prev_x = pcm[0];
    float prev_y = 0.0f;
    double sum_sq = 0.0;
    for (size_t i = 0; i < pcm.size(); ++i) {
        float x = pcm[i];
        float y = alpha * (prev_y + x - prev_x);
        prev_x = x;
        prev_y = y;
        pcm[i] = y;
        sum_sq += static_cast<double>(y) * static_cast<double>(y);
    }

    // 2. Gentle -18 dBFS RMS loudness leveling + soft-knee tanh broadcast ceiling (-1 dBFS)
    double rms = std::sqrt(sum_sq / static_cast<double>(pcm.size()));
    const float target_rms = 0.1259f; // -18 dBFS
    float gain = (rms > 1e-5) ? std::clamp(static_cast<float>(target_rms / rms), 0.35f, 3.5f) : 1.0f;
    const float ceiling = 0.891f; // -1 dBFS

    for (float& s : pcm) {
        float v = s * gain;
        if (std::fabs(v) > 0.65f) {
            v = ceiling * std::tanh(v / ceiling);
        }
        s = std::clamp(v, -0.99f, 0.99f);
    }
}

std::vector<uint8_t> encode_raw_pcm_16bit(const std::vector<float>& pcm) {
    std::vector<uint8_t> bytes;
    bytes.reserve(pcm.size() * 2);
    for (float s : pcm) {
        float clamped = std::clamp(s, -1.0f, 1.0f);
        int16_t iv = static_cast<int16_t>(std::lrintf(clamped * 32767.0f));
        push_u16(bytes, static_cast<uint16_t>(iv));
    }
    return bytes;
}

std::vector<uint8_t> encode_wav_16bit(const std::vector<float>& pcm, int sample_rate) {
    const uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
    std::vector<uint8_t> out;
    out.reserve(44 + data_bytes);

    out.insert(out.end(), {'R', 'I', 'F', 'F'});
    push_u32(out, 36 + data_bytes);
    out.insert(out.end(), {'W', 'A', 'V', 'E'});

    out.insert(out.end(), {'f', 'm', 't', ' '});
    push_u32(out, 16);                                       // PCM chunk size
    push_u16(out, 1);                                        // AudioFormat = PCM
    push_u16(out, 1);                                        // NumChannels = 1 (mono)
    push_u32(out, static_cast<uint32_t>(sample_rate));       // SampleRate
    push_u32(out, static_cast<uint32_t>(sample_rate * 2));   // ByteRate
    push_u16(out, 2);                                        // BlockAlign
    push_u16(out, 16);                                       // BitsPerSample

    out.insert(out.end(), {'d', 'a', 't', 'a'});
    push_u32(out, data_bytes);

    for (float s : pcm) {
        float clamped = std::clamp(s, -1.0f, 1.0f);
        int16_t iv = static_cast<int16_t>(std::lrintf(clamped * 32767.0f));
        push_u16(out, static_cast<uint16_t>(iv));
    }
    return out;
}

bool write_wav_file(const std::filesystem::path& path, const std::vector<float>& pcm, int sample_rate, std::string& error) {
    auto wav = encode_wav_16bit(pcm, sample_rate);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        error = "Failed to open output WAV path: " + path.string();
        return false;
    }
    f.write(reinterpret_cast<const char*>(wav.data()), static_cast<std::streamsize>(wav.size()));
    if (!f) {
        error = "Failed writing WAV data to: " + path.string();
        return false;
    }
    return true;
}

} // namespace haven_voice
