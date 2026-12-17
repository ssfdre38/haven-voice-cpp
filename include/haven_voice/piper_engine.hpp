// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Zero-SDK Dynamic ONNX Runtime C-API (v17 ABI) Piper / VITS Multi-Voice Neural TTS Backend

#pragma once

#include "haven_voice/voice_bank.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace haven_voice {

struct PiperSynthesisRequest {
    std::string text;
    std::string voice;
    float speed = 1.0f;
    int speaker_id = 0;
    bool sanitize_rp_text = true;
};

struct PiperSynthesisResult {
    bool ok = false;
    std::vector<float> pcm_24k;
    std::string resolved_voice;
    int native_sample_rate = 22050;
    double elapsed_ms = 0.0;
    double audio_sec = 0.0;
    std::string error;
};

class PiperEngine {
public:
    static constexpr int kOutputSampleRate = 24000;

    PiperEngine();
    ~PiperEngine();

    // Auto-discovers *.onnx + *.onnx.json Piper VITS models in piper_dir (uses shared onnxruntime dynamic lib).
    bool initialize(
        const std::filesystem::path& ort_library_path,
        const std::filesystem::path& piper_dir,
        int threads,
        std::string& error);

    void reload_voices();
    PiperSynthesisResult synthesize(const PiperSynthesisRequest& req);

    bool is_loaded() const { return !voices_.empty(); }
    bool has_voice(const std::string& voice_name) const;
    std::string resolve_voice_key(const std::string& voice_name) const;
    std::vector<VoiceDescriptor> list_voices() const;
    size_t voice_count() const { return voices_.size(); }
    const std::filesystem::path& models_dir() const { return piper_dir_; }

    static std::filesystem::path discover_piper_dir(const std::filesystem::path& override_dir = {});

private:
    struct PiperVoiceConfig {
        std::string id;
        std::filesystem::path onnx_path;
        std::filesystem::path json_path;
        int sample_rate = 22050;
        int num_speakers = 1;
        float noise_scale = 0.667f;
        float length_scale = 1.0f;
        float noise_w = 0.8f;
        std::unordered_map<std::string, std::vector<int64_t>> phoneme_id_map;
    };

    struct OrtImpl;
    std::unique_ptr<OrtImpl> ort_;
    std::filesystem::path ort_path_;
    std::filesystem::path piper_dir_;
    int threads_ = 0;
    std::unordered_map<std::string, PiperVoiceConfig> voices_;
    std::unordered_map<std::string, std::string> lower_index_;

    size_t scan_dir(const std::filesystem::path& dir);
    static std::vector<int64_t> text_to_piper_ids(const std::string& text, const PiperVoiceConfig& vcfg);
    static std::vector<float> resample_to_24k(const std::vector<float>& src, int src_sr);
};

} // namespace haven_voice
