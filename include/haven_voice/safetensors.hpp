// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Clean-Room ISO C++20 JSON Parser & Safetensors / Ollama Manifest Zero-Copy Loader

#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace haven_voice {

struct JsonVal {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> aval;
    std::map<std::string, JsonVal> oval;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const JsonVal* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = oval.find(key);
        return it == oval.end() ? nullptr : &it->second;
    }

    std::string str(const std::string& key, const std::string& def = "") const {
        const JsonVal* v = get(key);
        return (v && v->is_string()) ? v->sval : def;
    }

    double num(const std::string& key, double def = 0.0) const {
        const JsonVal* v = get(key);
        return (v && v->is_number()) ? v->nval : def;
    }

    int64_t integer(const std::string& key, int64_t def = 0) const {
        const JsonVal* v = get(key);
        return (v && v->is_number()) ? static_cast<int64_t>(v->nval) : def;
    }

    bool boolean(const std::string& key, bool def = false) const {
        const JsonVal* v = get(key);
        return (v && v->is_bool()) ? v->bval : def;
    }
};

bool parse_json(const std::string& text, JsonVal& out, std::string& error);
bool parse_json_file(const std::filesystem::path& path, JsonVal& out, std::string& error);
bool read_text_file(const std::filesystem::path& path, std::string& out, std::string& error);

struct TensorF32 {
    std::vector<int64_t> shape;
    std::vector<float> data;
    std::string orig_dtype; // "F32", "BF16", "F16"

    bool empty() const { return data.empty(); }
    size_t ndim() const { return shape.size(); }
    int64_t dim(size_t i) const { return i < shape.size() ? shape[i] : 0; }
    size_t numel() const { return data.size(); }
};

struct SafetensorsBundle {
    std::unordered_map<std::string, TensorF32> tensors;
    std::unordered_map<std::string, std::string> json_files; // e.g., "config.json", "generation_config.json", "tokenizer.json"

    const TensorF32* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    // Loads all F32/BF16/F16 tensors from a single .safetensors file into this bundle.
    // If rename_single_to is non-empty and the file contains a single tensor, stores it under rename_single_to.
    bool load_safetensors_file(
        const std::filesystem::path& path,
        std::string& error,
        const std::string& rename_single_to = "");

    // Loads a HuggingFace-style model directory (config.json, generation_config.json, tokenizer.json, *.safetensors).
    bool load_hf_directory(const std::filesystem::path& dir, std::string& error);

    // Zero-copy loads directly from an Ollama manifest file (e.g. ~/.ollama/models/manifests/registry.ollama.ai/library/phonon/ash).
    bool load_ollama_manifest(const std::filesystem::path& manifest_path, std::string& error);
};

// Helper: converts IEEE-754 half (FP16) and brain float (BF16) to float32.
float bf16_to_f32(uint16_t bits) noexcept;
float f16_to_f32(uint16_t bits) noexcept;

} // namespace haven_voice
