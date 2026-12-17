// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Haven Voice C++20 Multi-Model Sovereign Neural Speech Engine (Phonon C++20 · Kokoro-82M ONNX · Piper VITS ONNX)

#pragma once

#include "haven_voice/ort_session.hpp"
#include "haven_voice/phonon_engine.hpp"
#include "haven_voice/piper_engine.hpp"
#include "haven_voice/voice_bank.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace haven_voice {

struct VoiceEngineConfig {
    std::filesystem::path models_dir;       // Optional Kokoro neural directory override
    std::filesystem::path phonon_source;    // Optional Phonon HF folder or Ollama manifest path
    std::vector<std::filesystem::path> phonon_voice_dirs; // Optional extra *.safetensors Phonon voice dirs
    std::filesystem::path piper_dir;        // Optional Piper VITS *.onnx + *.onnx.json directory
    int threads = 0;                        // 0 = auto (physical cores clamped [2..8])
    bool apply_mastering = true;
};

struct SynthesisRequest {
    std::string model = "auto";  // "auto" | "haven-voice" | "phonon" | "kokoro" | "piper"
    std::string text;
    std::string voice = "ash";
    float speed = 1.0f;
    float temperature = -1.0f;   // Phonon sampling temperature (<0 = model default 0.3)
    int64_t seed = -1;           // Optional deterministic seed (<0 = random)
    bool apply_mastering = true;
    bool sanitize_rp_text = true;
};

struct SynthesisResult {
    bool ok = false;
    std::vector<float> pcm_24k;
    std::string ipa;
    std::string backend;         // "phonon" | "kokoro-82m" | "piper"
    std::string resolved_voice;
    double elapsed_ms = 0.0;
    double audio_sec = 0.0;
    std::string error;
};

struct ModelDescriptor {
    std::string id;              // "phonon" | "kokoro-82m" | "piper"
    std::string name;
    std::string runtime;         // "native-cpp20-avx2" | "onnxruntime-capi"
    bool loaded = false;
    size_t voices_count = 0;
    std::string source_path;
};

struct VoiceEngineTelemetry {
    bool loaded = false;
    std::string engine = "haven-voice";
    std::string version = HAVEN_VOICE_VERSION;
    std::string runtime_version; // ONNX Runtime version (if Kokoro/Piper loaded)
    bool kokoro_loaded = false;
    bool phonon_loaded = false;
    bool piper_loaded = false;
    std::string model_path;
    std::string voices_path;
    std::string custom_presets_path;
    std::string phonon_source;
    std::string piper_dir;
    size_t base_voices = 0;      // Kokoro base voices
    size_t custom_presets = 0;   // Kokoro / Vocal Forge presets
    size_t phonon_voices = 0;    // Gradium Phonon voices (Harper, Zoey, etc.)
    size_t piper_voices = 0;     // Piper VITS ONNX voices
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

    // Auto-discovers and initializes all available backends (Gradium Phonon C++20, Kokoro-82M ONNX, Piper VITS ONNX).
    // Succeeds if at least one backend initializes cleanly.
    bool initialize(const VoiceEngineConfig& cfg, std::string& error);

    // Reloads Vocal Forge custom_voices.json presets, Phonon *.safetensors voices, and Piper *.onnx voices live.
    void reload_presets();

    // Synthesizes 24 kHz float32 audio across the requested or auto-routed neural backend.
    SynthesisResult synthesize(const SynthesisRequest& req);

    std::vector<ModelDescriptor> list_models() const;
    std::vector<VoiceDescriptor> list_voices();
    std::vector<CustomVoicePreset> list_custom_presets();
    VoiceEngineTelemetry telemetry() const;

    bool is_loaded() const { return kokoro_loaded() || phonon_.is_loaded() || piper_.is_loaded(); }
    bool kokoro_loaded() const { return session_.is_loaded() && bank_.is_loaded(); }
    bool phonon_loaded() const { return phonon_.is_loaded(); }
    bool piper_loaded() const { return piper_.is_loaded(); }

    static std::filesystem::path discover_neural_dir(const std::filesystem::path& override_dir);

private:
    OrtKokoroSession session_;
    VoiceBank bank_;
    mutable std::mutex bank_mutex_;
    PhononEngine phonon_;
    PiperEngine piper_;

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

    SynthesisResult synthesize_kokoro(const SynthesisRequest& req);
    SynthesisResult synthesize_phonon(const SynthesisRequest& req);
    SynthesisResult synthesize_piper(const SynthesisRequest& req);
    std::string resolve_backend(const std::string& requested_model, const std::string& voice) const;
    void record_stats(double audio_sec, double compute_sec);
};

} // namespace haven_voice
