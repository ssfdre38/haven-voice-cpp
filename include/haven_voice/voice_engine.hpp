// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Haven Voice C++20 Sovereign Neural Speech Engine

#pragma once

#include "haven_voice/voice_bank.hpp"
#include "haven_voice/ort_session.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace haven_voice {

struct VoiceEngineConfig {
    std::filesystem::path models_dir; // Optional override; auto-discovers ~/HavenSuite/models/voices & LocalAppData/VocalForge/neural
    int threads = 0;                  // 0 = auto (physical cores clamped [2..8])
    bool apply_mastering = true;
};

struct SynthesisRequest {
    std::string text;
    std::string voice = "ash";
    float speed = 1.0f;
    bool apply_mastering = true;
    bool sanitize_rp_text = true;
};

struct SynthesisResult {
    bool ok = false;
    std::vector<float> pcm_24k;
    std::string ipa;
    std::string resolved_voice;
    double elapsed_ms = 0.0;
    double audio_sec = 0.0;
    std::string error;
};

struct VoiceEngineTelemetry {
    bool loaded = false;
    std::string engine = "haven-voice";
    std::string version = HAVEN_VOICE_VERSION;
    std::string runtime_version;
    std::string model_path;
    std::string voices_path;
    std::string custom_presets_path;
    size_t base_voices = 0;
    size_t custom_presets = 0;
    int sample_rate = 24000;
    bool avx2 = false;
    uint64_t total_syntheses = 0;
    double total_audio_sec = 0.0;
    double avg_rtf = 0.0;
    double uptime_sec = 0.0;
};

class VoiceEngine {
public:
    static constexpr int kSampleRate = 24000;

    VoiceEngine();
    ~VoiceEngine() = default;

    // Auto-discovers neural voice assets (or uses cfg.models_dir) and loads Kokoro-82M + 54 voices + Vocal Forge presets.
    bool initialize(const VoiceEngineConfig& cfg, std::string& error);

    // Reloads custom_voices.json presets (automatically called when file mtime changes).
    void reload_presets();

    // Synthesizes 24kHz float32 audio cleanly across sentences with broadcast mastering.
    SynthesisResult synthesize(const SynthesisRequest& req);

    std::vector<VoiceDescriptor> list_voices();
    std::vector<CustomVoicePreset> list_custom_presets();
    VoiceEngineTelemetry telemetry() const;
    bool is_loaded() const { return session_.is_loaded() && bank_.is_loaded(); }

    static std::filesystem::path discover_neural_dir(const std::filesystem::path& override_dir);

private:
    OrtKokoroSession session_;
    VoiceBank bank_;
    mutable std::mutex bank_mutex_;
    std::filesystem::path neural_dir_;
    std::filesystem::path model_path_;
    std::filesystem::path voices_path_;
    std::filesystem::path ort_path_;
    std::filesystem::path custom_presets_path_;
    bool default_mastering_ = true;

    std::chrono::steady_clock::time_point started_at_;
    std::atomic<uint64_t> total_syntheses_{0};
    mutable std::mutex stats_mutex_;
    double total_audio_sec_ = 0.0;
    double total_compute_sec_ = 0.0;
};

} // namespace haven_voice
