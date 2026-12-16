// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Zero-Dependency Kokoro Voice Bank (.bin ZIP/NPY) + Vocal Forge custom_voices.json & AVX2 Blender

#include "haven_voice/voice_bank.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace haven_voice {

namespace {

uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

std::string trim_copy(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) b++;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) e--;
    return std::string(s.substr(b, e - b));
}

// Lightweight JSON string/number extraction for custom_voices.json array of preset objects
bool extract_json_string(const std::string& obj, const std::string& key, std::string& out) {
    std::string needle = "\"" + key + "\"";
    auto pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    auto colon = obj.find(':', pos + needle.size());
    if (colon == std::string::npos) return false;
    auto q1 = obj.find('"', colon + 1);
    if (q1 == std::string::npos) return false;
    std::string val;
    for (size_t i = q1 + 1; i < obj.size(); ++i) {
        if (obj[i] == '\\' && i + 1 < obj.size()) {
            char esc = obj[++i];
            if (esc == 'n') val.push_back('\n');
            else if (esc == 't') val.push_back('\t');
            else val.push_back(esc);
        } else if (obj[i] == '"') {
            out = std::move(val);
            return true;
        } else {
            val.push_back(obj[i]);
        }
    }
    return false;
}

bool extract_json_float(const std::string& obj, const std::string& key, float& out) {
    std::string needle = "\"" + key + "\"";
    auto pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    auto colon = obj.find(':', pos + needle.size());
    if (colon == std::string::npos) return false;
    size_t p = colon + 1;
    while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) p++;
    size_t e = p;
    while (e < obj.size() && (std::isdigit(static_cast<unsigned char>(obj[e])) || obj[e] == '-' || obj[e] == '+' || obj[e] == '.' || obj[e] == 'e' || obj[e] == 'E')) e++;
    if (e == p) return false;
    try {
        out = std::stof(obj.substr(p, e - p));
        return true;
    } catch (...) {
        return false;
    }
}

const std::unordered_map<std::string, std::string>& get_builtin_aliases() {
    static const std::unordered_map<std::string, std::string> kAliases = {
        {"default", "af_heart"},
        {"ash", "0.65*af_heart+0.35*af_bella"},
        {"daniel", "0.50*am_fenrir+0.35*am_eric+0.15*am_michael"},
        {"ava", "0.55*af_nova+0.45*af_sky"},
        {"haven", "0.50*af_bella+0.50*af_aoede"},
        {"alloy", "af_alloy"},
        {"echo", "am_echo"},
        {"fable", "bf_emma"},
        {"onyx", "am_onyx"},
        {"nova", "af_nova"},
        {"shimmer", "af_sky"}
    };
    return kAliases;
}

} // namespace

std::string VoiceBank::to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

void VoiceBank::axpy_256(float* dst, const float* src, float weight) {
#if defined(__AVX2__)
    const __m256 w = _mm256_set1_ps(weight);
    for (size_t i = 0; i < kStyleDim; i += 8) {
        __m256 a = _mm256_loadu_ps(dst + i);
        __m256 b = _mm256_loadu_ps(src + i);
        a = _mm256_fmadd_ps(b, w, a);
        _mm256_storeu_ps(dst + i, a);
    }
#else
    for (size_t i = 0; i < kStyleDim; ++i) dst[i] += src[i] * weight;
#endif
}

void VoiceBank::seed_default_presets() {
    auto add = [&](const char* name, const char* recipe, float speed, const char* notes) {
        std::string key = to_lower_ascii(name);
        if (presets_.find(key) == presets_.end()) {
            presets_[key] = CustomVoicePreset{name, recipe, speed, 0.0f, 0.0f, notes};
        }
    };
    add("ash", "0.65*af_heart+0.35*af_bella", 1.0f, "Warm expressive Haven companion");
    add("daniel", "0.50*am_fenrir+0.35*am_eric+0.15*am_michael", 1.0f, "Warm American baritenor");
    add("ava", "0.55*af_nova+0.45*af_sky", 1.02f, "Bright crisp assistant companion");
    add("haven", "0.50*af_bella+0.50*af_aoede", 0.98f, "Calm velvety narrator voice");
}

bool VoiceBank::load_voices_bin(const std::filesystem::path& voices_bin_path, std::string& error) {
    std::ifstream f(voices_bin_path, std::ios::binary | std::ios::ate);
    if (!f) {
        error = "Failed to open voices bank: " + voices_bin_path.string();
        return false;
    }
    const auto fsize = static_cast<size_t>(f.tellg());
    if (fsize < 64) {
        error = "Voice bank file too small: " + voices_bin_path.string();
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(fsize);
    if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(fsize))) {
        error = "Failed to read voices bank file";
        return false;
    }

    // Locate ZIP End of Central Directory (PK\x05\x06)
    size_t eocd = std::string::npos;
    size_t min_scan = (fsize > 65557) ? (fsize - 65557) : 0;
    for (size_t i = fsize - 22; ; --i) {
        if (buf[i] == 0x50 && buf[i + 1] == 0x4B && buf[i + 2] == 0x05 && buf[i + 3] == 0x06) {
            eocd = i;
            break;
        }
        if (i == min_scan) break;
    }
    if (eocd == std::string::npos) {
        error = "Invalid ZIP/NPZ format (missing EOCD) in " + voices_bin_path.string();
        return false;
    }

    uint16_t entry_count = rd_u16(&buf[eocd + 10]);
    uint32_t cd_offset = rd_u32(&buf[eocd + 16]);
    size_t pos = cd_offset;

    voices_.clear();

    for (uint16_t idx = 0; idx < entry_count && pos + 46 <= eocd; ++idx) {
        if (!(buf[pos] == 0x50 && buf[pos + 1] == 0x4B && buf[pos + 2] == 0x01 && buf[pos + 3] == 0x02))
            break;

        uint16_t method = rd_u16(&buf[pos + 10]);
        uint32_t comp_size = rd_u32(&buf[pos + 20]);
        uint16_t name_len = rd_u16(&buf[pos + 28]);
        uint16_t extra_len = rd_u16(&buf[pos + 30]);
        uint16_t comment_len = rd_u16(&buf[pos + 32]);
        uint32_t local_off = rd_u32(&buf[pos + 42]);

        std::string entry_name(reinterpret_cast<const char*>(&buf[pos + 46]), name_len);
        pos += 46 + name_len + extra_len + comment_len;

        if (method != 0) continue; // Kokoro voices-v1.0.bin stores uncompressed .npy entries (method=0)
        if (entry_name.size() < 5 || to_lower_ascii(entry_name.substr(entry_name.size() - 4)) != ".npy")
            continue;

        if (static_cast<size_t>(local_off) + 30 > fsize) continue;
        if (!(buf[local_off] == 0x50 && buf[local_off + 1] == 0x4B && buf[local_off + 2] == 0x03 && buf[local_off + 3] == 0x04))
            continue;

        uint16_t l_name_len = rd_u16(&buf[local_off + 26]);
        uint16_t l_extra_len = rd_u16(&buf[local_off + 28]);
        size_t data_pos = static_cast<size_t>(local_off) + 30 + l_name_len + l_extra_len;
        if (data_pos + comp_size > fsize || comp_size < 16) continue;

        const uint8_t* npy = &buf[data_pos];
        if (npy[0] != 0x93 || npy[1] != 'N' || npy[2] != 'U' || npy[3] != 'M') continue;

        uint8_t major = npy[6];
        size_t hdr_len = (major >= 2) ? rd_u32(npy + 8) : rd_u16(npy + 8);
        size_t payload_off = (major >= 2 ? 12 : 10) + hdr_len;
        if (payload_off >= comp_size) continue;

        size_t float_count = (comp_size - payload_off) / sizeof(float);
        size_t rows = float_count / kStyleDim;
        if (rows == 0) continue;

        std::filesystem::path p(entry_name);
        std::string voice_name = to_lower_ascii(p.stem().string());

        std::vector<std::array<float, kStyleDim>> mat(rows);
        const uint8_t* fbytes = npy + payload_off;
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(mat[r].data(), fbytes + r * kStyleDim * sizeof(float), kStyleDim * sizeof(float));
        }
        voices_[voice_name] = std::move(mat);
    }

    if (voices_.empty()) {
        error = "No .npy voice style matrices found inside " + voices_bin_path.string();
        return false;
    }

    seed_default_presets();
    return true;
}

void VoiceBank::load_custom_presets(const std::filesystem::path& custom_json_path) {
    custom_json_path_ = custom_json_path;
    presets_.clear();
    seed_default_presets();

    std::error_code ec;
    if (custom_json_path_.empty() || !std::filesystem::exists(custom_json_path_, ec)) {
        has_custom_mtime_ = false;
        return;
    }

    custom_json_mtime_ = std::filesystem::last_write_time(custom_json_path_, ec);
    has_custom_mtime_ = !ec;

    std::ifstream f(custom_json_path_);
    if (!f) return;
    std::stringstream ss;
    ss << f.rdbuf();
    std::string content = ss.str();

    // Parse top-level JSON array of objects: [ { ... }, { ... } ]
    size_t pos = 0;
    while (true) {
        auto ob = content.find('{', pos);
        if (ob == std::string::npos) break;
        auto cb = content.find('}', ob + 1);
        if (cb == std::string::npos) break;
        std::string obj = content.substr(ob, cb - ob + 1);
        pos = cb + 1;

        CustomVoicePreset p;
        if (!extract_json_string(obj, "Name", p.name))
            extract_json_string(obj, "name", p.name);
        if (!extract_json_string(obj, "Recipe", p.recipe))
            extract_json_string(obj, "recipe", p.recipe);
        if (!extract_json_float(obj, "Speed", p.speed))
            extract_json_float(obj, "speed", p.speed);
        if (!extract_json_float(obj, "PitchSemitones", p.pitch_semitones))
            extract_json_float(obj, "pitchSemitones", p.pitch_semitones);
        if (!extract_json_float(obj, "FormantSemitones", p.formant_semitones))
            extract_json_float(obj, "formantSemitones", p.formant_semitones);
        if (!extract_json_string(obj, "Notes", p.notes))
            extract_json_string(obj, "notes", p.notes);

        p.name = trim_copy(p.name);
        p.recipe = trim_copy(p.recipe);
        if (!p.name.empty() && !p.recipe.empty()) {
            if (p.speed < 0.5f || p.speed > 2.0f) p.speed = 1.0f;
            presets_[to_lower_ascii(p.name)] = std::move(p);
        }
    }
}

void VoiceBank::reload_custom_presets_if_changed() {
    if (custom_json_path_.empty()) return;
    std::error_code ec;
    if (!std::filesystem::exists(custom_json_path_, ec)) return;
    auto mt = std::filesystem::last_write_time(custom_json_path_, ec);
    if (ec) return;
    if (!has_custom_mtime_ || mt != custom_json_mtime_) {
        load_custom_presets(custom_json_path_);
    }
}

std::array<float, VoiceBank::kStyleDim> VoiceBank::resolve_style(
    const std::string& voice_spec,
    int row_index,
    float requested_speed,
    float& out_effective_speed) const {
    out_effective_speed = std::clamp(requested_speed, 0.5f, 2.0f);
    std::array<float, kStyleDim> blended{};
    blended.fill(0.0f);
    if (voices_.empty()) return blended;

    std::string spec = trim_copy(voice_spec);
    if (spec.empty()) spec = "ash";
    std::string lower = to_lower_ascii(spec);

    // 1. Check Vocal Forge custom presets first
    if (auto pit = presets_.find(lower); pit != presets_.end()) {
        spec = pit->second.recipe;
        if (std::fabs(requested_speed - 1.0f) < 0.005f && std::fabs(pit->second.speed - 1.0f) >= 0.005f) {
            out_effective_speed = std::clamp(pit->second.speed, 0.5f, 2.0f);
        }
    } else if (auto ait = get_builtin_aliases().find(lower); ait != get_builtin_aliases().end()) {
        spec = ait->second;
    }

    // 2. Parse convex multi-voice blend recipe ("0.65*af_heart+0.35*af_bella")
    float total_weight = 0.0f;
    size_t start = 0;
    while (start < spec.size()) {
        auto plus = spec.find('+', start);
        std::string part = trim_copy(plus == std::string::npos ? spec.substr(start) : spec.substr(start, plus - start));
        start = (plus == std::string::npos) ? spec.size() : (plus + 1);
        if (part.empty()) continue;

        float weight = 1.0f;
        std::string name = part;
        auto star = part.find('*');
        if (star != std::string::npos && star > 0) {
            try {
                float w = std::stof(trim_copy(part.substr(0, star)));
                if (w > 0.0f) {
                    weight = w;
                    name = trim_copy(part.substr(star + 1));
                }
            } catch (...) {}
        }

        std::string key = to_lower_ascii(name);
        if (auto ait = get_builtin_aliases().find(key); ait != get_builtin_aliases().end() && ait->second.find('+') == std::string::npos) {
            key = ait->second;
        }

        auto vit = voices_.find(key);
        if (vit == voices_.end()) vit = voices_.find("af_heart");
        if (vit == voices_.end()) vit = voices_.begin();

        const auto& mat = vit->second;
        int r = std::clamp(row_index, 0, static_cast<int>(mat.size()) - 1);
        axpy_256(blended.data(), mat[static_cast<size_t>(r)].data(), weight);
        total_weight += weight;
    }

    if (total_weight > 1e-5f) {
        float inv = 1.0f / total_weight;
        for (float& v : blended) v *= inv;
    }
    return blended;
}

std::vector<std::string> VoiceBank::base_voice_names() const {
    std::vector<std::string> names;
    names.reserve(voices_.size());
    for (const auto& kv : voices_) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    return names;
}

std::vector<CustomVoicePreset> VoiceBank::custom_presets() const {
    std::vector<CustomVoicePreset> out;
    out.reserve(presets_.size());
    for (const auto& kv : presets_) out.push_back(kv.second);
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
    return out;
}

std::vector<VoiceDescriptor> VoiceBank::all_descriptors() const {
    std::vector<VoiceDescriptor> out;
    // Custom Vocal Forge presets first so companion voices (ash, daniel, ava, haven) appear right at the top!
    for (const auto& p : custom_presets()) {
        std::string label = p.notes.empty() ? p.name : (p.name + " (" + p.notes + ")");
        out.push_back(VoiceDescriptor{p.name, label, "vocal-forge-preset", p.recipe, p.notes});
    }
    for (const auto& v : base_voice_names()) {
        out.push_back(VoiceDescriptor{v, v, "kokoro-82m", v, "Kokoro-82M studio voice"});
    }
    return out;
}

} // namespace haven_voice
