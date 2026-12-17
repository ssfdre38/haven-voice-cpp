// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Clean-Room ISO C++20 + AVX2/FMA Gradium Phonon Neural Speech Engine (Zero MLX / Zero Python)

#pragma once

#include "haven_voice/safetensors.hpp"
#include "haven_voice/voice_bank.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace haven_voice {

struct PhononConfig {
    int flow_d_model = 512;
    int flow_num_heads = 8;
    int flow_num_layers = 6;
    float flow_max_period = 10000.0f;
    int flow_depth = 6;
    int latent_dim = 32;

    int mimi_sample_rate = 24000;
    double mimi_frame_rate = 12.5;
    int mimi_dilation_base = 2;
    int mimi_num_heads = 8;
    int mimi_num_layers = 2;
    int mimi_context = 250;
    float mimi_max_period = 10000.0f;

    float temperature = 0.3f;
    int lsd_decode_steps = 1;
    float eos_threshold = 4.0f;
};

struct PhononSynthesisRequest {
    std::string text;
    std::string voice = "Harper";
    float speed = 1.0f;
    float temperature = -1.0f; // < 0 uses checkpoint default (0.3)
    int64_t seed = -1;         // < 0 uses random seed
    bool sanitize_rp_text = true;
};

struct PhononSynthesisResult {
    bool ok = false;
    std::vector<float> pcm_24k;
    std::string resolved_voice;
    int frames_generated = 0;
    double elapsed_ms = 0.0;
    double audio_sec = 0.0;
    std::string error;
};

class PhononUnigramTokenizer {
public:
    bool load_from_json_text(const std::string& json_text, std::string& error);
    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::vector<std::string> split_chunks(const std::string& raw_text, std::string& error) const;
    bool is_loaded() const { return !pieces_.empty(); }
    size_t vocab_size() const { return pieces_.size(); }

    static std::string normalize_phonon_text(const std::string& input);
    static bool prepare_text(const std::string& text, std::string& out_text, int& out_frames_after_eos);

private:
    struct SpecialToken {
        int32_t id = 0;
        std::string content;
        bool special = false;
    };

    std::vector<std::string> pieces_;
    std::vector<double> scores_;
    std::array<int32_t, 256> byte_ids_{};
    std::vector<int> piece_bytes_;
    std::unordered_map<std::string, int32_t> ids_;
    std::vector<SpecialToken> specials_;
    std::vector<bool> special_ids_;
    size_t max_piece_len_ = 0;
    int32_t unk_id_ = 0;
    double unk_score_ = -100.0;

    void encode_text_segment(const std::string& text, std::vector<int32_t>& out) const;
    void encode_word(const std::string& s, std::vector<int32_t>& out) const;
    std::vector<std::string> fit_chunks(std::vector<std::string> chunks, std::string& error) const;
    size_t cut_words(const std::vector<std::string>& words, size_t min_side) const;
};

class PhononEngine {
public:
    static constexpr int kSampleRate = 24000;

    PhononEngine();
    ~PhononEngine();

    // Loads Phonon from either a HuggingFace directory (model.safetensors + config.json + tokenizer.json)
    // or directly zero-copy from an Ollama manifest file (e.g. ~/.ollama/models/manifests/.../phonon/ash).
    bool initialize(
        const std::filesystem::path& model_source,
        const std::vector<std::filesystem::path>& extra_voice_dirs,
        int threads,
        std::string& error);

    // Scans additional directories for *.safetensors Phonon speaker latent files (e.g., gradium/phonon-voices).
    size_t scan_voice_directories(const std::vector<std::filesystem::path>& dirs);
    void reload_voices();

    // Synthesizes 24 kHz float32 audio natively on CPU (AVX2/FMA + multi-threaded).
    PhononSynthesisResult synthesize(const PhononSynthesisRequest& req);

    bool is_loaded() const { return loaded_; }
    bool has_voice(const std::string& voice_name) const;
    std::string resolve_voice_key(const std::string& voice_name) const;
    std::vector<VoiceDescriptor> list_voices() const;
    size_t voice_count() const;
    const PhononConfig& config() const { return cfg_; }
    const std::filesystem::path& source_path() const { return source_path_; }

    // Auto-discovers installed Phonon weights (HF folder or Ollama phonon:ash / phonon:en manifest).
    static std::filesystem::path discover_model_source(const std::filesystem::path& override_path = {});
    static std::vector<std::filesystem::path> discover_voice_dirs(const std::filesystem::path& model_source);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PhononConfig cfg_;
    std::filesystem::path source_path_;
    std::vector<std::filesystem::path> voice_dirs_;
    bool loaded_ = false;
};

} // namespace haven_voice
