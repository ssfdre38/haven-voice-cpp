// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Zero-Dependency Kokoro Voice Bank (.bin ZIP/NPY) + Vocal Forge custom_voices.json & AVX2 Blender

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace haven_voice {

struct CustomVoicePreset {
    std::string name;
    std::string recipe;
    float speed = 1.0f;
    float pitch_semitones = 0.0f;
    float formant_semitones = 0.0f;
    std::string notes;
};

struct VoiceDescriptor {
    std::string id;
    std::string name;
    std::string engine; // "kokoro-82m" | "vocal-forge-preset"
    std::string recipe;
    std::string notes;
};

class VoiceBank {
public:
    static constexpr size_t kStyleDim = 256;

    // Loads uncompressed ZIP/NPZ Kokoro voices-v1.0.bin (54 studio voices x [rows][256] float32).
    bool load_voices_bin(const std::filesystem::path& voices_bin_path, std::string& error);

    // Loads/hot-reloads custom voice presets from Vocal Forge custom_voices.json (plus seeded companion presets).
    void load_custom_presets(const std::filesystem::path& custom_json_path);
    void reload_custom_presets_if_changed();

    // Resolves a voice name, alias, custom preset, or convex recipe ("0.65*af_heart+0.35*af_bella")
    // into a 256-dim style vector for the given phoneme-length row index, plus effective speed override.
    std::array<float, kStyleDim> resolve_style(
        const std::string& voice_spec,
        int row_index,
        float requested_speed,
        float& out_effective_speed) const;

    std::vector<std::string> base_voice_names() const;
    std::vector<CustomVoicePreset> custom_presets() const;
    std::vector<VoiceDescriptor> all_descriptors() const;

    size_t base_voice_count() const { return voices_.size(); }
    size_t custom_preset_count() const { return presets_.size(); }
    bool is_loaded() const { return !voices_.empty(); }

private:
    std::unordered_map<std::string, std::vector<std::array<float, kStyleDim>>> voices_;
    std::unordered_map<std::string, CustomVoicePreset> presets_;
    std::filesystem::path custom_json_path_;
    std::filesystem::file_time_type custom_json_mtime_{};
    bool has_custom_mtime_ = false;

    void seed_default_presets();
    static std::string to_lower_ascii(const std::string& s);
    static void axpy_256(float* dst, const float* src, float weight);
};

} // namespace haven_voice
