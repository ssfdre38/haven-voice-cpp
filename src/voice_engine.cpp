// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Haven Voice C++20 Multi-Model Sovereign Neural Speech Engine (Phonon C++20 · Kokoro-82M ONNX · Piper VITS ONNX)

#include "haven_voice/voice_engine.hpp"
#include "haven_voice/audio_dsp.hpp"
#include "haven_voice/g2p.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>

namespace haven_voice {

namespace {

std::string get_env_str(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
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

std::filesystem::path find_ort_library(const std::filesystem::path& neural_dir) {
    std::error_code ec;
#ifdef _WIN32
    const char* ort_name = "onnxruntime.dll";
#elif defined(__APPLE__)
    const char* ort_name = "libonnxruntime.dylib";
#else
    const char* ort_name = "libonnxruntime.so";
#endif
    if (!neural_dir.empty() && std::filesystem::exists(neural_dir / ort_name, ec)) {
        return neural_dir / ort_name;
    }
    if (std::filesystem::exists(std::filesystem::current_path() / ort_name, ec)) {
        return std::filesystem::current_path() / ort_name;
    }
    return {};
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
    ort_path_ = find_ort_library(neural_dir_);
    model_path_ = std::filesystem::exists(neural_dir_ / "kokoro-v1.0.int8.onnx", ec)
        ? (neural_dir_ / "kokoro-v1.0.int8.onnx")
        : (neural_dir_ / "kokoro-v1.0.onnx");
    voices_path_ = neural_dir_ / "voices-v1.0.bin";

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

    std::string kokoro_err;
    if (dir_has_kokoro_pack(neural_dir_)) {
        bool bank_ok = false;
        {
            std::lock_guard<std::mutex> lk(bank_mutex_);
            bank_ok = bank_.load_voices_bin(voices_path_, kokoro_err);
            if (bank_ok) bank_.load_custom_presets(custom_presets_path_);
        }
        if (bank_ok && session_.load(ort_path_, model_path_, cfg.threads, kokoro_err)) {
            // Fast 1-phoneme arena warmup pass so first Kokoro request hits hot buffers
            float eff = 1.0f;
            std::array<float, VoiceBank::kStyleDim> warm_style{};
            {
                std::lock_guard<std::mutex> lk(bank_mutex_);
                warm_style = bank_.resolve_style("af_heart", 1, 1.0f, eff);
            }
            std::vector<int64_t> warm_tokens = {0, 50, 51, 0};
            std::vector<float> warm_out;
            std::string warm_err;
            session_.run(warm_tokens, warm_style.data(), 1.0f, warm_out, warm_err);
        }
    } else {
        kokoro_err = "Kokoro-82M pack not found in " + neural_dir_.string();
    }

    // Native bare-metal C++20 Gradium Phonon backend (zero MLX, zero ONNX, zero Python)
    std::string phonon_err;
    phonon_.initialize(cfg.phonon_source, cfg.phonon_voice_dirs, cfg.threads, phonon_err);

    // Optional Piper VITS ONNX backend (reuses shared onnxruntime dynamic lib)
    std::string piper_err;
    if (!ort_path_.empty()) {
        piper_.initialize(ort_path_, cfg.piper_dir, cfg.threads, piper_err);
    }

    if (!is_loaded()) {
        std::ostringstream ss;
        ss << "No neural voice backend could be initialized. "
           << "[Kokoro]: " << kokoro_err << " | [Phonon]: " << phonon_err;
        if (!piper_err.empty()) ss << " | [Piper]: " << piper_err;
        error = ss.str();
        return false;
    }

    return true;
}

void VoiceEngine::reload_presets() {
    if (kokoro_loaded()) {
        std::lock_guard<std::mutex> lk(bank_mutex_);
        bank_.load_custom_presets(custom_presets_path_);
    }
    if (phonon_.is_loaded()) {
        phonon_.reload_voices();
    }
    if (piper_.is_loaded()) {
        piper_.reload_voices();
    }
}

std::vector<ModelDescriptor> VoiceEngine::list_models() const {
    std::vector<ModelDescriptor> out;
    if (phonon_.is_loaded()) {
        ModelDescriptor m;
        m.id = "phonon";
        m.name = "Gradium Phonon TTS (Bare-Metal C++20)";
        m.runtime = "native-cpp20-avx2";
        m.loaded = true;
        m.voices_count = phonon_.voice_count();
        m.source_path = phonon_.source_path().string();
        out.push_back(std::move(m));
    }
    if (kokoro_loaded()) {
        ModelDescriptor m;
        m.id = "kokoro-82m";
        m.name = "Kokoro-82M v1.0 Neural ONNX";
        m.runtime = "onnxruntime-capi";
        m.loaded = true;
        {
            std::lock_guard<std::mutex> lk(bank_mutex_);
            m.voices_count = bank_.base_voice_count() + bank_.custom_preset_count();
        }
        m.source_path = model_path_.string();
        out.push_back(std::move(m));
    }
    if (piper_.is_loaded()) {
        ModelDescriptor m;
        m.id = "piper";
        m.name = "Piper VITS Multi-Voice ONNX";
        m.runtime = "onnxruntime-capi";
        m.loaded = true;
        m.voices_count = piper_.voice_count();
        m.source_path = piper_.models_dir().string();
        out.push_back(std::move(m));
    }
    return out;
}

std::vector<VoiceDescriptor> VoiceEngine::list_voices() {
    std::vector<VoiceDescriptor> all;
    if (phonon_.is_loaded()) {
        auto pv = phonon_.list_voices();
        all.insert(all.end(), std::make_move_iterator(pv.begin()), std::make_move_iterator(pv.end()));
    }
    if (kokoro_loaded()) {
        std::lock_guard<std::mutex> lk(bank_mutex_);
        bank_.reload_custom_presets_if_changed();
        auto kv = bank_.all_descriptors();
        all.insert(all.end(), std::make_move_iterator(kv.begin()), std::make_move_iterator(kv.end()));
    }
    if (piper_.is_loaded()) {
        auto iv = piper_.list_voices();
        all.insert(all.end(), std::make_move_iterator(iv.begin()), std::make_move_iterator(iv.end()));
    }
    return all;
}

std::vector<CustomVoicePreset> VoiceEngine::list_custom_presets() {
    if (!kokoro_loaded()) return {};
    std::lock_guard<std::mutex> lk(bank_mutex_);
    bank_.reload_custom_presets_if_changed();
    return bank_.custom_presets();
}

std::string VoiceEngine::resolve_backend(const std::string& requested_model, const std::string& voice) const {
    const std::string m = to_lower_ascii(requested_model);
    const std::string v = to_lower_ascii(voice);

    // 1. Explicit voice prefix always wins ("phonon:Harper", "kokoro:ash", "piper:en_US-lessac")
    if (v.rfind("phonon:", 0) == 0 && phonon_.is_loaded()) return "phonon";
    if (v.rfind("kokoro:", 0) == 0 && kokoro_loaded()) return "kokoro-82m";
    if (v.rfind("piper:", 0) == 0 && piper_.is_loaded()) return "piper";

    // 2. Explicit model selector
    if (!m.empty() && m != "auto" && m != "haven-voice" && m != "tts-1" && m != "tts-1-hd") {
        if ((m == "phonon" || m.rfind("phonon:", 0) == 0 || m == "gradium-phonon") && phonon_.is_loaded()) return "phonon";
        if ((m == "kokoro" || m == "kokoro-82m" || m.rfind("kokoro", 0) == 0) && kokoro_loaded()) return "kokoro-82m";
        if ((m == "piper" || m == "vits" || m.rfind("piper", 0) == 0) && piper_.is_loaded()) return "piper";
    }

    // 3. Auto-routing by voice profile
    // Inline blend recipes ("0.65*af_heart+0.35*af_bella") belong to Kokoro
    if ((voice.find('*') != std::string::npos || voice.find('+') != std::string::npos) && kokoro_loaded()) {
        return "kokoro-82m";
    }
    // If Phonon is loaded and owns this voice (Harper, ash, Zoey, Zira, Delia, etc.), route to Phonon
    if (phonon_.is_loaded() && phonon_.has_voice(voice)) {
        return "phonon";
    }
    // If Piper is loaded and owns this voice, route to Piper
    if (piper_.is_loaded() && piper_.has_voice(voice)) {
        return "piper";
    }
    // Default fallback priority: Kokoro -> Phonon -> Piper
    if (kokoro_loaded()) return "kokoro-82m";
    if (phonon_.is_loaded()) return "phonon";
    if (piper_.is_loaded()) return "piper";
    return {};
}

void VoiceEngine::record_stats(double audio_sec, double compute_sec) {
    total_syntheses_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(stats_mutex_);
    total_audio_sec_ += audio_sec;
    total_compute_sec_ += compute_sec;
}

SynthesisResult VoiceEngine::synthesize(const SynthesisRequest& req) {
    SynthesisResult res;
    if (!is_loaded()) {
        res.error = "Haven Voice engine is not initialized.";
        return res;
    }

    std::string voice = req.voice.empty() ? "ash" : req.voice;
    std::string backend = resolve_backend(req.model, voice);
    if (backend == "phonon") return synthesize_phonon(req);
    if (backend == "piper") return synthesize_piper(req);
    if (backend == "kokoro-82m") return synthesize_kokoro(req);

    res.error = "Requested voice backend '" + req.model + "' is not loaded.";
    return res;
}

SynthesisResult VoiceEngine::synthesize_phonon(const SynthesisRequest& req) {
    SynthesisResult res;
    res.backend = "phonon";

    PhononSynthesisRequest preq;
    preq.text = req.text;
    preq.voice = req.voice.empty() ? "Harper" : req.voice;
    preq.speed = req.speed;
    preq.temperature = req.temperature;
    preq.seed = req.seed;
    preq.sanitize_rp_text = req.sanitize_rp_text;

    auto pres = phonon_.synthesize(preq);
    if (!pres.ok) {
        res.error = pres.error;
        return res;
    }

    res.pcm_24k = std::move(pres.pcm_24k);
    if (req.apply_mastering && default_mastering_) {
        apply_broadcast_mastering(res.pcm_24k, kSampleRate);
    }
    res.ok = true;
    res.resolved_voice = "phonon:" + pres.resolved_voice;
    res.elapsed_ms = pres.elapsed_ms;
    res.audio_sec = static_cast<double>(res.pcm_24k.size()) / static_cast<double>(kSampleRate);
    record_stats(res.audio_sec, res.elapsed_ms / 1000.0);
    return res;
}

SynthesisResult VoiceEngine::synthesize_piper(const SynthesisRequest& req) {
    SynthesisResult res;
    res.backend = "piper";

    PiperSynthesisRequest ireq;
    ireq.text = req.text;
    ireq.voice = req.voice;
    ireq.speed = req.speed;
    ireq.sanitize_rp_text = req.sanitize_rp_text;

    auto ires = piper_.synthesize(ireq);
    if (!ires.ok) {
        res.error = ires.error;
        return res;
    }

    res.pcm_24k = std::move(ires.pcm_24k);
    if (req.apply_mastering && default_mastering_) {
        apply_broadcast_mastering(res.pcm_24k, kSampleRate);
    }
    res.ok = true;
    res.resolved_voice = "piper:" + ires.resolved_voice;
    res.elapsed_ms = ires.elapsed_ms;
    res.audio_sec = static_cast<double>(res.pcm_24k.size()) / static_cast<double>(kSampleRate);
    record_stats(res.audio_sec, res.elapsed_ms / 1000.0);
    return res;
}

SynthesisResult VoiceEngine::synthesize_kokoro(const SynthesisRequest& req) {
    SynthesisResult res;
    res.backend = "kokoro-82m";
    if (!kokoro_loaded()) {
        res.error = "Kokoro-82M backend is not initialized.";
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
    if (to_lower_ascii(voice_id).rfind("kokoro:", 0) == 0) voice_id = voice_id.substr(7);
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
        apply_edge_fades(chunk_audio, 96);
        if (!chunk_audio.empty()) {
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
    record_stats(audio_sec, elapsed_sec);
    return res;
}

VoiceEngineTelemetry VoiceEngine::telemetry() const {
    VoiceEngineTelemetry t;
    t.loaded = is_loaded();
    t.kokoro_loaded = kokoro_loaded();
    t.phonon_loaded = phonon_.is_loaded();
    t.piper_loaded = piper_.is_loaded();
    t.runtime_version = session_.runtime_version();
    t.model_path = model_path_.string();
    t.voices_path = voices_path_.string();
    t.custom_presets_path = custom_presets_path_.string();
    t.phonon_source = phonon_.source_path().string();
    t.piper_dir = piper_.models_dir().string();
    if (kokoro_loaded()) {
        std::lock_guard<std::mutex> lk(bank_mutex_);
        t.base_voices = bank_.base_voice_count();
        t.custom_presets = bank_.custom_preset_count();
    }
    t.phonon_voices = phonon_.voice_count();
    t.piper_voices = piper_.voice_count();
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
