// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Haven Voice C++20 Sovereign Neural Speech Engine

#include "haven_voice/voice_engine.hpp"
#include "haven_voice/audio_dsp.hpp"
#include "haven_voice/g2p.hpp"

#include <algorithm>
#include <cstdlib>

namespace haven_voice {

namespace {

std::string get_env_str(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

bool dir_has_kokoro_pack(const std::filesystem::path& dir) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::exists(dir, ec)) return false;
#ifdef _WIN32
    const char* ort_name = "onnxruntime.dll";
#elif defined(__APPLE__)
    const char* ort_name = "libonnxruntime.dylib";
#else
    const char* ort_name = "libonnxruntime.so";
#endif
    bool has_ort = std::filesystem::exists(dir / ort_name, ec);
    bool has_model = std::filesystem::exists(dir / "kokoro-v1.0.int8.onnx", ec) ||
                     std::filesystem::exists(dir / "kokoro-v1.0.onnx", ec);
    bool has_voices = std::filesystem::exists(dir / "voices-v1.0.bin", ec);
    return has_ort && has_model && has_voices;
}

} // namespace

VoiceEngine::VoiceEngine()
    : started_at_(std::chrono::steady_clock::now()) {}

std::filesystem::path VoiceEngine::discover_neural_dir(const std::filesystem::path& override_dir) {
    if (!override_dir.empty() && dir_has_kokoro_pack(override_dir))
        return override_dir;

    std::vector<std::filesystem::path> candidates;
    if (!override_dir.empty()) candidates.push_back(override_dir);

    std::string env_dir = get_env_str("HAVEN_VOICE_MODELS_DIR");
    if (!env_dir.empty()) candidates.emplace_back(env_dir);

#ifdef _WIN32
    std::string user_profile = get_env_str("USERPROFILE");
    std::string local_app = get_env_str("LOCALAPPDATA");
    if (!user_profile.empty()) {
        candidates.push_back(std::filesystem::path(user_profile) / "HavenSuite" / "models" / "voices");
        candidates.push_back(std::filesystem::path(user_profile) / "HavenSuite" / "models" / "voice");
    }
    if (!local_app.empty()) {
        candidates.push_back(std::filesystem::path(local_app) / "VocalForge" / "neural");
        candidates.push_back(std::filesystem::path(local_app) / "HavenVoice" / "neural");
    }
#else
    std::string home = get_env_str("HOME");
    if (!home.empty()) {
        candidates.push_back(std::filesystem::path(home) / "HavenSuite" / "models" / "voices");
        candidates.push_back(std::filesystem::path(home) / ".local" / "share" / "VocalForge" / "neural");
        candidates.push_back(std::filesystem::path(home) / ".local" / "share" / "HavenVoice" / "neural");
    }
#endif

    candidates.push_back(std::filesystem::current_path() / "models" / "voices");
    candidates.push_back(std::filesystem::current_path() / "models");
    candidates.push_back(std::filesystem::current_path());

    for (const auto& c : candidates) {
        if (dir_has_kokoro_pack(c)) return c;
    }
    return override_dir.empty() ? (candidates.empty() ? std::filesystem::path() : candidates.front()) : override_dir;
}

bool VoiceEngine::initialize(const VoiceEngineConfig& cfg, std::string& error) {
    default_mastering_ = cfg.apply_mastering;
    neural_dir_ = discover_neural_dir(cfg.models_dir);

    std::error_code ec;
#ifdef _WIN32
    ort_path_ = neural_dir_ / "onnxruntime.dll";
#elif defined(__APPLE__)
    ort_path_ = neural_dir_ / "libonnxruntime.dylib";
#else
    ort_path_ = neural_dir_ / "libonnxruntime.so";
#endif

    model_path_ = std::filesystem::exists(neural_dir_ / "kokoro-v1.0.int8.onnx", ec)
        ? (neural_dir_ / "kokoro-v1.0.int8.onnx")
        : (neural_dir_ / "kokoro-v1.0.onnx");
    voices_path_ = neural_dir_ / "voices-v1.0.bin";

    // Prefer Vocal Forge's shared custom_voices.json so any blend forged in Vocal Forge appears instantly!
    custom_presets_path_ = neural_dir_ / "custom_voices.json";
    if (!std::filesystem::exists(custom_presets_path_, ec)) {
#ifdef _WIN32
        std::string local_app = get_env_str("LOCALAPPDATA");
        if (!local_app.empty()) {
            auto vf_json = std::filesystem::path(local_app) / "VocalForge" / "neural" / "custom_voices.json";
            if (std::filesystem::exists(vf_json, ec)) custom_presets_path_ = vf_json;
        }
#else
        std::string home = get_env_str("HOME");
        if (!home.empty()) {
            auto vf_json = std::filesystem::path(home) / ".local" / "share" / "VocalForge" / "neural" / "custom_voices.json";
            if (std::filesystem::exists(vf_json, ec)) custom_presets_path_ = vf_json;
        }
#endif
    }

    {
        std::lock_guard<std::mutex> lk(bank_mutex_);
        if (!bank_.load_voices_bin(voices_path_, error))
            return false;
        bank_.load_custom_presets(custom_presets_path_);
    }

    if (!session_.load(ort_path_, model_path_, cfg.threads, error))
        return false;

    // Fast 1-phoneme arena warmup pass so the very first speech request hits hot CPU caches & pre-allocated buffers
    {
        float eff = 1.0f;
        std::array<float, VoiceBank::kStyleDim> warm_style{};
        {
            std::lock_guard<std::mutex> lk(bank_mutex_);
            warm_style = bank_.resolve_style("af_heart", 1, 1.0f, eff);
        }
        std::vector<int64_t> warm_tokens = {0, 50, 51, 0}; // "hi"
        std::vector<float> warm_out;
        std::string warm_err;
        session_.run(warm_tokens, warm_style.data(), 1.0f, warm_out, warm_err);
    }

    return true;
}

void VoiceEngine::reload_presets() {
    std::lock_guard<std::mutex> lk(bank_mutex_);
    bank_.load_custom_presets(custom_presets_path_);
}

std::vector<VoiceDescriptor> VoiceEngine::list_voices() {
    std::lock_guard<std::mutex> lk(bank_mutex_);
    bank_.reload_custom_presets_if_changed();
    return bank_.all_descriptors();
}

std::vector<CustomVoicePreset> VoiceEngine::list_custom_presets() {
    std::lock_guard<std::mutex> lk(bank_mutex_);
    bank_.reload_custom_presets_if_changed();
    return bank_.custom_presets();
}

SynthesisResult VoiceEngine::synthesize(const SynthesisRequest& req) {
    SynthesisResult res;
    if (!is_loaded()) {
        res.error = "Haven Voice engine is not initialized.";
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::string clean_text = req.sanitize_rp_text ? sanitize_spoken_text(req.text) : req.text;
    if (clean_text.empty()) {
        res.error = "Input text is empty after sanitization.";
        return res;
    }

    auto sentences = split_sentences(clean_text, 240);
    if (sentences.empty()) {
        res.error = "No speakable sentences found.";
        return res;
    }

    std::string voice_id = req.voice.empty() ? "ash" : req.voice;
    res.resolved_voice = voice_id;

    {
        std::lock_guard<std::mutex> lk(bank_mutex_);
        bank_.reload_custom_presets_if_changed();
    }

    std::vector<std::vector<float>> chunks;
    std::vector<size_t> gap_after;
    chunks.reserve(sentences.size());
    gap_after.reserve(sentences.size());
    std::string all_ipa;

    for (const auto& sent : sentences) {
        auto encoded = encode_kokoro_tokens(sent);
        if (encoded.tokens.size() <= 2) continue;
        if (!all_ipa.empty()) all_ipa.push_back(' ');
        all_ipa += encoded.ipa;

        int style_row = std::clamp(static_cast<int>(encoded.tokens.size()) - 2, 0, 509);
        float eff_speed = req.speed;
        std::array<float, VoiceBank::kStyleDim> style{};
        {
            std::lock_guard<std::mutex> lk(bank_mutex_);
            style = bank_.resolve_style(voice_id, style_row, req.speed, eff_speed);
        }

        std::vector<float> chunk_audio;
        std::string err;
        if (!session_.run(encoded.tokens, style.data(), eff_speed, chunk_audio, err)) {
            res.error = err;
            return res;
        }
        trim_silence(chunk_audio, kSampleRate, 0.003f);
        apply_edge_fades(chunk_audio, 96); // 4ms raised-cosine splice protection
        if (!chunk_audio.empty()) {
            // Punctuation-aware natural breath pause between stitched chunks
            double pause_sec = 0.14;
            if (!sent.empty()) {
                char end_ch = sent.back();
                if (end_ch == '.' || end_ch == '!' || end_ch == '?') pause_sec = 0.18;
                else if (end_ch == ',' || end_ch == ';' || end_ch == ':') pause_sec = 0.10;
            }
            if (sent.size() >= 3 && sent.compare(sent.size() - 3, 3, "...") == 0) pause_sec = 0.24;
            chunks.push_back(std::move(chunk_audio));
            gap_after.push_back(static_cast<size_t>(kSampleRate * pause_sec));
        }
    }

    if (chunks.empty()) {
        res.pcm_24k.assign(2400, 0.0f);
        res.ok = true;
        return res;
    }

    size_t total_samples = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        total_samples += chunks[i].size();
        if (i + 1 < chunks.size()) total_samples += gap_after[i];
    }

    res.pcm_24k.assign(total_samples, 0.0f);
    size_t off = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        std::copy(chunks[i].begin(), chunks[i].end(), res.pcm_24k.begin() + static_cast<std::ptrdiff_t>(off));
        off += chunks[i].size();
        if (i + 1 < chunks.size()) off += gap_after[i];
    }

    if (req.apply_mastering && default_mastering_) {
        apply_broadcast_mastering(res.pcm_24k, kSampleRate);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    const double audio_sec = static_cast<double>(res.pcm_24k.size()) / static_cast<double>(kSampleRate);

    res.ok = true;
    res.ipa = std::move(all_ipa);
    res.elapsed_ms = elapsed_sec * 1000.0;
    res.audio_sec = audio_sec;

    total_syntheses_.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(stats_mutex_);
        total_audio_sec_ += audio_sec;
        total_compute_sec_ += elapsed_sec;
    }
    return res;
}

VoiceEngineTelemetry VoiceEngine::telemetry() const {
    VoiceEngineTelemetry t;
    t.loaded = is_loaded();
    t.runtime_version = session_.runtime_version();
    t.model_path = model_path_.string();
    t.voices_path = voices_path_.string();
    t.custom_presets_path = custom_presets_path_.string();
    {
        std::lock_guard<std::mutex> lk(bank_mutex_);
        t.base_voices = bank_.base_voice_count();
        t.custom_presets = bank_.custom_preset_count();
    }
#if defined(__AVX2__)
    t.avx2 = true;
#else
    t.avx2 = false;
#endif
    t.total_syntheses = total_syntheses_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(stats_mutex_);
        t.total_audio_sec = total_audio_sec_;
        t.avg_rtf = (total_audio_sec_ > 1e-4) ? (total_compute_sec_ / total_audio_sec_) : 0.0;
    }
    t.uptime_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - started_at_).count();
    return t;
}

} // namespace haven_voice
