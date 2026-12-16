// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Zero-SDK Dynamic ONNX Runtime C-API (v17 ABI) Loader for Bare-Metal Kokoro-82M Inference

#pragma once

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace haven_voice {

class OrtKokoroSession {
public:
    OrtKokoroSession() = default;
    ~OrtKokoroSession();

    OrtKokoroSession(const OrtKokoroSession&) = delete;
    OrtKokoroSession& operator=(const OrtKokoroSession&) = delete;

    bool load(
        const std::filesystem::path& ort_library_path,
        const std::filesystem::path& model_path,
        int intra_op_threads,
        std::string& error);

    void unload();

    bool is_loaded() const { return session_ != nullptr; }
    const std::string& runtime_version() const { return runtime_version_; }

    // Thread-safe Kokoro-82M forward pass: (tokens[1, N], style[1, 256], speed[1]) -> 24kHz float32 audio.
    bool run(
        const std::vector<int64_t>& tokens,
        const float* style256,
        float speed,
        std::vector<float>& out_audio,
        std::string& error);

private:
    void* lib_handle_ = nullptr;
    void** api_ = nullptr;
    void* env_ = nullptr;
    void* session_opts_ = nullptr;
    void* session_ = nullptr;
    void* mem_info_ = nullptr;
    std::string runtime_version_;
    std::string tok_input_name_ = "tokens";
    std::string style_input_name_ = "style";
    std::string speed_input_name_ = "speed";
    std::string audio_output_name_ = "audio";
    mutable std::mutex run_mutex_;

    bool check_status(void* status, std::string& error) const;
    void query_io_names();
};

} // namespace haven_voice
