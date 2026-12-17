// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Clean-Room ISO C++20 JSON Parser & Safetensors / Ollama Manifest Zero-Copy Loader

#include "haven_voice/safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace haven_voice {

float bf16_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float f16_to_f32(uint16_t h) noexcept {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t frac = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (frac == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((frac & 0x0400u) == 0) {
                frac <<= 1;
                exp--;
            }
            frac &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (frac << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

namespace {

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonVal& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "Unexpected trailing characters in JSON at byte " + std::to_string(pos_);
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[pos_]);
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') pos_++;
            else break;
        }
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp < 0x80) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFF) {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            err = "Expected '\"' at byte " + std::to_string(pos_);
            return false;
        }
        pos_++;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) { err = "Unterminated escape in JSON string"; return false; }
                char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) { err = "Invalid \\uXXXX escape"; return false; }
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            size_t saved = pos_;
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                pos_ = saved;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "Unterminated JSON string";
        return false;
    }

    bool parse_number(JsonVal& out, std::string& err) {
        size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') pos_++;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) pos_++;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            pos_++;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) pos_++;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            pos_++;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) pos_++;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) pos_++;
        }
        if (pos_ == start) {
            err = "Invalid JSON number at byte " + std::to_string(start);
            return false;
        }
        const char* begin = s_.c_str() + start;
        char* endp = nullptr;
        double val = std::strtod(begin, &endp);
        if (endp == begin) {
            err = "Failed parsing JSON number at byte " + std::to_string(start);
            return false;
        }
        out.type = JsonVal::Type::Number;
        out.nval = val;
        return true;
    }

    bool parse_value(JsonVal& out, std::string& err) {
        skip_ws();
        if (pos_ >= s_.size()) { err = "Unexpected end of JSON"; return false; }
        char c = s_[pos_];
        if (c == '"') {
            out.type = JsonVal::Type::String;
            return parse_string(out.sval, err);
        }
        if (c == '{') {
            pos_++;
            out.type = JsonVal::Type::Object;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { pos_++; return true; }
            while (pos_ < s_.size()) {
                skip_ws();
                std::string key;
                if (!parse_string(key, err)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') {
                    err = "Expected ':' after object key at byte " + std::to_string(pos_);
                    return false;
                }
                pos_++;
                JsonVal val;
                if (!parse_value(val, err)) return false;
                out.oval.emplace(std::move(key), std::move(val));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { pos_++; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { pos_++; return true; }
                err = "Expected ',' or '}' in JSON object at byte " + std::to_string(pos_);
                return false;
            }
            err = "Unterminated JSON object";
            return false;
        }
        if (c == '[') {
            pos_++;
            out.type = JsonVal::Type::Array;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { pos_++; return true; }
            while (pos_ < s_.size()) {
                JsonVal item;
                if (!parse_value(item, err)) return false;
                out.aval.push_back(std::move(item));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { pos_++; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { pos_++; return true; }
                err = "Expected ',' or ']' in JSON array at byte " + std::to_string(pos_);
                return false;
            }
            err = "Unterminated JSON array";
            return false;
        }
        if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out.type = JsonVal::Type::Bool;
            out.bval = true;
            return true;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out.type = JsonVal::Type::Bool;
            out.bval = false;
            return true;
        }
        if (s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out.type = JsonVal::Type::Null;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number(out, err);
        }
        err = std::string("Unexpected JSON token '") + c + "' at byte " + std::to_string(pos_);
        return false;
    }
};

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

std::filesystem::path find_ollama_blobs_dir(const std::filesystem::path& manifest_path) {
    // Typical path: <models>/manifests/registry.ollama.ai/library/phonon/ash -> <models>/blobs
    std::filesystem::path cur = manifest_path.parent_path();
    for (int depth = 0; depth < 8 && !cur.empty(); ++depth) {
        auto cand = cur / "blobs";
        std::error_code ec;
        if (std::filesystem::is_directory(cand, ec)) return cand;
        auto parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    return {};
}

} // namespace

bool parse_json(const std::string& text, JsonVal& out, std::string& error) {
    JsonParser p(text);
    return p.parse(out, error);
}

bool read_text_file(const std::filesystem::path& path, std::string& out, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "Failed to open file: " + path.string();
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool parse_json_file(const std::filesystem::path& path, JsonVal& out, std::string& error) {
    std::string raw;
    if (!read_text_file(path, raw, error)) return false;
    return parse_json(raw, out, error);
}

bool SafetensorsBundle::load_safetensors_file(
    const std::filesystem::path& path,
    std::string& error,
    const std::string& rename_single_to) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        error = "Failed to open safetensors file: " + path.string();
        return false;
    }
    const std::streamsize file_sz = in.tellg();
    if (file_sz < 10) {
        error = "Safetensors file too small: " + path.string();
        return false;
    }
    in.seekg(0, std::ios::beg);

    uint64_t header_len = 0;
    if (!in.read(reinterpret_cast<char*>(&header_len), 8)) {
        error = "Failed reading safetensors header length: " + path.string();
        return false;
    }
    if (header_len == 0 || header_len > 64ull * 1024ull * 1024ull || 8ull + header_len > static_cast<uint64_t>(file_sz)) {
        error = "Invalid safetensors header length in " + path.string();
        return false;
    }

    std::string header_str(static_cast<size_t>(header_len), '\0');
    if (!in.read(header_str.data(), static_cast<std::streamsize>(header_len))) {
        error = "Failed reading safetensors JSON header: " + path.string();
        return false;
    }

    JsonVal header;
    if (!parse_json(header_str, header, error) || !header.is_object()) {
        error = "Invalid safetensors JSON header in " + path.string() + ": " + error;
        return false;
    }

    const uint64_t data_base = 8ull + header_len;
    const uint64_t payload_bytes = static_cast<uint64_t>(file_sz) - data_base;

    std::vector<uint8_t> payload(static_cast<size_t>(payload_bytes));
    if (payload_bytes > 0) {
        if (!in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload_bytes))) {
            error = "Failed reading safetensors tensor payload: " + path.string();
            return false;
        }
    }

    size_t tensor_entries = 0;
    for (const auto& [k, _] : header.oval) {
        if (k != "__metadata__") tensor_entries++;
    }

    for (const auto& [k, v] : header.oval) {
        if (k == "__metadata__") continue;
        if (!v.is_object()) continue;

        const std::string dtype = v.str("dtype");
        const JsonVal* shape_v = v.get("shape");
        const JsonVal* offs_v = v.get("data_offsets");
        if (!shape_v || !shape_v->is_array() || !offs_v || !offs_v->is_array() || offs_v->aval.size() != 2) {
            error = "Malformed tensor entry '" + k + "' in " + path.string();
            return false;
        }

        const uint64_t off0 = static_cast<uint64_t>(offs_v->aval[0].nval);
        const uint64_t off1 = static_cast<uint64_t>(offs_v->aval[1].nval);
        if (off1 < off0 || off1 > payload_bytes) {
            error = "Out-of-range data_offsets for tensor '" + k + "' in " + path.string();
            return false;
        }

        TensorF32 t;
        t.orig_dtype = dtype;
        size_t numel = 1;
        for (const auto& dv : shape_v->aval) {
            int64_t d = static_cast<int64_t>(dv.nval);
            t.shape.push_back(d);
            if (d > 0) numel *= static_cast<size_t>(d);
            else numel = 0;
        }
        const size_t byte_len = static_cast<size_t>(off1 - off0);
        const uint8_t* src = payload.data() + off0;

        if (dtype == "F32") {
            if (byte_len != numel * 4) {
                error = "Size mismatch for F32 tensor '" + k + "'";
                return false;
            }
            t.data.resize(numel);
            if (numel > 0) std::memcpy(t.data.data(), src, byte_len);
        } else if (dtype == "BF16") {
            if (byte_len != numel * 2) {
                error = "Size mismatch for BF16 tensor '" + k + "'";
                return false;
            }
            t.data.resize(numel);
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < numel; ++i) t.data[i] = bf16_to_f32(u16[i]);
        } else if (dtype == "F16") {
            if (byte_len != numel * 2) {
                error = "Size mismatch for F16 tensor '" + k + "'";
                return false;
            }
            t.data.resize(numel);
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < numel; ++i) t.data[i] = f16_to_f32(u16[i]);
        } else {
            // Skip non-floating metadata/quant tensors gracefully unless needed
            continue;
        }

        std::string target_name = (!rename_single_to.empty() && tensor_entries == 1) ? rename_single_to : k;
        tensors[std::move(target_name)] = std::move(t);
    }

    return true;
}

bool SafetensorsBundle::load_hf_directory(const std::filesystem::path& dir, std::string& error) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        error = "Model directory does not exist: " + dir.string();
        return false;
    }

    for (const char* jname : {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"}) {
        auto jp = dir / jname;
        if (std::filesystem::is_regular_file(jp, ec)) {
            std::string raw;
            if (read_text_file(jp, raw, error)) {
                json_files[jname] = std::move(raw);
            }
        }
    }

    std::vector<std::filesystem::path> st_files;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (ends_with_ci(entry.path().filename().string(), ".safetensors")) {
            st_files.push_back(entry.path());
        }
    }
    std::sort(st_files.begin(), st_files.end());
    if (st_files.empty()) {
        error = "No .safetensors files found in " + dir.string();
        return false;
    }
    for (const auto& p : st_files) {
        if (!load_safetensors_file(p, error)) return false;
    }
    return true;
}

bool SafetensorsBundle::load_ollama_manifest(const std::filesystem::path& manifest_path, std::string& error) {
    JsonVal manifest;
    if (!parse_json_file(manifest_path, manifest, error)) return false;
    const JsonVal* layers = manifest.get("layers");
    if (!layers || !layers->is_array()) {
        error = "Ollama manifest missing 'layers' array: " + manifest_path.string();
        return false;
    }

    const std::filesystem::path blobs_dir = find_ollama_blobs_dir(manifest_path);
    if (blobs_dir.empty()) {
        error = "Could not locate Ollama blobs directory for manifest: " + manifest_path.string();
        return false;
    }

    for (const auto& layer : layers->aval) {
        const std::string media = layer.str("mediaType");
        const std::string digest = layer.str("digest");
        const std::string name = layer.str("name");
        if (digest.empty()) continue;

        std::string blob_name = digest;
        for (char& c : blob_name) {
            if (c == ':') c = '-';
        }
        const std::filesystem::path blob_path = blobs_dir / blob_name;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(blob_path, ec)) continue;

        if (media == "application/vnd.ollama.image.tensor") {
            if (!load_safetensors_file(blob_path, error, name)) return false;
        } else if (media == "application/vnd.ollama.image.json" && !name.empty()) {
            std::string raw;
            if (!read_text_file(blob_path, raw, error)) return false;
            json_files[name] = std::move(raw);
        }
    }

    if (tensors.empty()) {
        error = "No tensors loaded from Ollama manifest: " + manifest_path.string();
        return false;
    }
    return true;
}

} // namespace haven_voice
