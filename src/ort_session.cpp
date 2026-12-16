// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Zero-SDK Dynamic ONNX Runtime C-API (v17 ABI) Loader for Bare-Metal Kokoro-82M Inference

#include "haven_voice/ort_session.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <thread>

#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define ORT_CALL __stdcall
#else
#include <dlfcn.h>
#define ORT_CALL
#endif

namespace haven_voice {

namespace {

constexpr uint32_t kOrtApiVersion = 17;
constexpr int kOrtLoggingLevelWarning = 2;
constexpr int kOrtEnableAll = 99;
constexpr int kOrtArenaAllocator = 1;
constexpr int kOrtMemTypeDefault = 0;
constexpr int kOnnxTypeFloat = 1;
constexpr int kOnnxTypeInt64 = 7;

// Verified zero-based OrtApi v17 function pointer slots from official onnxruntime_c_api.h
constexpr size_t kSlotGetErrorMessage = 2;
constexpr size_t kSlotCreateEnv = 3;
constexpr size_t kSlotCreateSession = 7;
constexpr size_t kSlotRun = 9;
constexpr size_t kSlotCreateSessionOptions = 10;
constexpr size_t kSlotSetExecutionMode = 13;
constexpr size_t kSlotEnableMemPattern = 16;
constexpr size_t kSlotEnableCpuMemArena = 18;
constexpr size_t kSlotSetGraphOptLevel = 23;
constexpr size_t kSlotSetIntraOpThreads = 24;
constexpr size_t kSlotSetInterOpThreads = 25;
constexpr size_t kSlotSessionGetInputCount = 30;
constexpr size_t kSlotSessionGetOutputCount = 31;
constexpr size_t kSlotSessionGetInputName = 36;
constexpr size_t kSlotSessionGetOutputName = 37;
constexpr size_t kSlotCreateTensorWithData = 49;
constexpr size_t kSlotGetTensorMutableData = 51;
constexpr size_t kSlotGetTensorShapeElementCount = 64;
constexpr size_t kSlotGetTensorTypeAndShape = 65;
constexpr size_t kSlotCreateCpuMemoryInfo = 69;
constexpr size_t kSlotAllocatorFree = 76;
constexpr size_t kSlotGetAllocatorWithDefaultOptions = 78;
constexpr size_t kSlotReleaseEnv = 92;
constexpr size_t kSlotReleaseStatus = 93;
constexpr size_t kSlotReleaseMemoryInfo = 94;
constexpr size_t kSlotReleaseSession = 95;
constexpr size_t kSlotReleaseValue = 96;
constexpr size_t kSlotReleaseTensorTypeAndShapeInfo = 99;
constexpr size_t kSlotReleaseSessionOptions = 100;
constexpr size_t kSlotAddSessionConfigEntry = 130;

struct OrtApiBaseRaw {
    void** (ORT_CALL *GetApi)(uint32_t version);
    const char* (ORT_CALL *GetVersionString)();
};

using FnOrtGetApiBase = const OrtApiBaseRaw* (ORT_CALL *)();
using FnGetErrorMessage = const char* (ORT_CALL *)(const void* status);
using FnCreateEnv = void* (ORT_CALL *)(int log_level, const char* logid, void** out);
#ifdef _WIN32
using FnCreateSession = void* (ORT_CALL *)(const void* env, const wchar_t* model_path, const void* options, void** out);
#else
using FnCreateSession = void* (ORT_CALL *)(const void* env, const char* model_path, const void* options, void** out);
#endif
using FnCreateSessionOptions = void* (ORT_CALL *)(void** out);
using FnSetExecutionMode = void* (ORT_CALL *)(void* options, int mode);
using FnEnableOptFlag = void* (ORT_CALL *)(void* options);
using FnSetGraphOptLevel = void* (ORT_CALL *)(void* options, int level);
using FnSetIntraOpThreads = void* (ORT_CALL *)(void* options, int threads);
using FnSetInterOpThreads = void* (ORT_CALL *)(void* options, int threads);
using FnAddSessionConfigEntry = void* (ORT_CALL *)(void* options, const char* key, const char* val);
using FnSessionGetIoCount = void* (ORT_CALL *)(const void* sess, size_t* out);
using FnSessionGetIoName = void* (ORT_CALL *)(const void* sess, size_t idx, void* allocator, char** out);
using FnGetDefaultAllocator = void* (ORT_CALL *)(void** out);
using FnAllocatorFree = void* (ORT_CALL *)(void* allocator, void* p);
using FnCreateCpuMemoryInfo = void* (ORT_CALL *)(int alloc_type, int mem_type, void** out);
using FnCreateTensorWithData = void* (ORT_CALL *)(const void* info, void* p_data, size_t p_data_len, const int64_t* shape, size_t shape_len, int type, void** out);
using FnRun = void* (ORT_CALL *)(void* sess, const void* run_opts, const char* const* in_names, const void* const* in_vals, size_t in_len, const char* const* out_names, size_t out_len, void** out_vals);
using FnGetTensorTypeAndShape = void* (ORT_CALL *)(const void* val, void** out);
using FnGetTensorShapeElemCount = void* (ORT_CALL *)(const void* info, size_t* out);
using FnGetTensorMutableData = void* (ORT_CALL *)(void* val, void** out);
using FnReleasePtr = void (ORT_CALL *)(void* p);

bool contains_ci(const std::string& hay, const char* needle) {
    std::string h = hay;
    std::string n = needle;
    for (char& c : h) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (char& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return h.find(n) != std::string::npos;
}

} // namespace

OrtKokoroSession::~OrtKokoroSession() {
    unload();
}

void OrtKokoroSession::unload() {
    std::lock_guard<std::mutex> lk(run_mutex_);
    if (api_ != nullptr) {
        auto rel_mem = reinterpret_cast<FnReleasePtr>(api_[kSlotReleaseMemoryInfo]);
        auto rel_sess = reinterpret_cast<FnReleasePtr>(api_[kSlotReleaseSession]);
        auto rel_opts = reinterpret_cast<FnReleasePtr>(api_[kSlotReleaseSessionOptions]);
        auto rel_env = reinterpret_cast<FnReleasePtr>(api_[kSlotReleaseEnv]);
        if (mem_info_) { rel_mem(mem_info_); mem_info_ = nullptr; }
        if (session_) { rel_sess(session_); session_ = nullptr; }
        if (session_opts_) { rel_opts(session_opts_); session_opts_ = nullptr; }
        if (env_) { rel_env(env_); env_ = nullptr; }
        api_ = nullptr;
    }
    if (lib_handle_) {
#ifdef _WIN32
        FreeLibrary(static_cast<HMODULE>(lib_handle_));
#else
        dlclose(lib_handle_);
#endif
        lib_handle_ = nullptr;
    }
}

bool OrtKokoroSession::check_status(void* status, std::string& error) const {
    if (status == nullptr) return true;
    auto get_msg = reinterpret_cast<FnGetErrorMessage>(api_[kSlotGetErrorMessage]);
    auto rel_st = reinterpret_cast<FnReleasePtr>(api_[kSlotReleaseStatus]);
    const char* msg = get_msg(status);
    error = msg ? std::string("ONNX Runtime error: ") + msg : "ONNX Runtime unknown error";
    rel_st(status);
    return false;
}

void OrtKokoroSession::query_io_names() {
    auto get_alloc = reinterpret_cast<FnGetDefaultAllocator>(api_[kSlotGetAllocatorWithDefaultOptions]);
    auto free_alloc = reinterpret_cast<FnAllocatorFree>(api_[kSlotAllocatorFree]);
    auto get_in_cnt = reinterpret_cast<FnSessionGetIoCount>(api_[kSlotSessionGetInputCount]);
    auto get_out_cnt = reinterpret_cast<FnSessionGetIoCount>(api_[kSlotSessionGetOutputCount]);
    auto get_in_name = reinterpret_cast<FnSessionGetIoName>(api_[kSlotSessionGetInputName]);
    auto get_out_name = reinterpret_cast<FnSessionGetIoName>(api_[kSlotSessionGetOutputName]);

    void* alloc = nullptr;
    std::string err;
    if (!check_status(get_alloc(&alloc), err) || !alloc) return;

    size_t in_cnt = 0;
    if (check_status(get_in_cnt(session_, &in_cnt), err)) {
        std::vector<std::string> ins;
        for (size_t i = 0; i < in_cnt; ++i) {
            char* name = nullptr;
            if (check_status(get_in_name(session_, i, alloc, &name), err) && name) {
                ins.emplace_back(name);
                free_alloc(alloc, name);
            }
        }
        for (const auto& s : ins) {
            if (contains_ci(s, "token") || contains_ci(s, "input_ids")) tok_input_name_ = s;
            else if (contains_ci(s, "style")) style_input_name_ = s;
            else if (contains_ci(s, "speed")) speed_input_name_ = s;
        }
    }

    size_t out_cnt = 0;
    if (check_status(get_out_cnt(session_, &out_cnt), err)) {
        for (size_t i = 0; i < out_cnt; ++i) {
            char* name = nullptr;
            if (check_status(get_out_name(session_, i, alloc, &name), err) && name) {
                std::string s(name);
                free_alloc(alloc, name);
                if (i == 0 || contains_ci(s, "audio") || contains_ci(s, "wave")) {
                    audio_output_name_ = s;
                    if (contains_ci(s, "audio") || contains_ci(s, "wave")) break;
                }
            }
        }
    }
}

bool OrtKokoroSession::load(
    const std::filesystem::path& ort_library_path,
    const std::filesystem::path& model_path,
    int intra_op_threads,
    std::string& error) {
    unload();

    std::error_code ec;
    if (!std::filesystem::exists(ort_library_path, ec)) {
        error = "ONNX Runtime library not found: " + ort_library_path.string();
        return false;
    }
    if (!std::filesystem::exists(model_path, ec)) {
        error = "Kokoro ONNX model not found: " + model_path.string();
        return false;
    }

#ifdef _WIN32
    HMODULE mod = LoadLibraryW(ort_library_path.c_str());
    if (!mod) {
        error = "LoadLibraryW failed for: " + ort_library_path.string();
        return false;
    }
    lib_handle_ = static_cast<void*>(mod);
    auto get_api_base = reinterpret_cast<FnOrtGetApiBase>(GetProcAddress(mod, "OrtGetApiBase"));
#else
    void* mod = dlopen(ort_library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!mod) {
        error = std::string("dlopen failed: ") + (dlerror() ? dlerror() : "unknown");
        return false;
    }
    lib_handle_ = mod;
    auto get_api_base = reinterpret_cast<FnOrtGetApiBase>(dlsym(mod, "OrtGetApiBase"));
#endif

    if (!get_api_base) {
        error = "Export OrtGetApiBase not found in ONNX Runtime library.";
        unload();
        return false;
    }

    const OrtApiBaseRaw* base = get_api_base();
    if (!base || !base->GetApi) {
        error = "OrtGetApiBase returned invalid descriptor.";
        unload();
        return false;
    }

    runtime_version_ = base->GetVersionString ? base->GetVersionString() : "unknown";
    api_ = base->GetApi(kOrtApiVersion);
    if (!api_) {
        error = "ONNX Runtime does not support C API v17 (found " + runtime_version_ + ").";
        unload();
        return false;
    }

    auto create_env = reinterpret_cast<FnCreateEnv>(api_[kSlotCreateEnv]);
    auto create_opts = reinterpret_cast<FnCreateSessionOptions>(api_[kSlotCreateSessionOptions]);
    auto set_exec_mode = reinterpret_cast<FnSetExecutionMode>(api_[kSlotSetExecutionMode]);
    auto enable_mem_pattern = reinterpret_cast<FnEnableOptFlag>(api_[kSlotEnableMemPattern]);
    auto enable_cpu_arena = reinterpret_cast<FnEnableOptFlag>(api_[kSlotEnableCpuMemArena]);
    auto set_intra_threads = reinterpret_cast<FnSetIntraOpThreads>(api_[kSlotSetIntraOpThreads]);
    auto set_inter_threads = reinterpret_cast<FnSetInterOpThreads>(api_[kSlotSetInterOpThreads]);
    auto set_opt = reinterpret_cast<FnSetGraphOptLevel>(api_[kSlotSetGraphOptLevel]);
    auto add_cfg = reinterpret_cast<FnAddSessionConfigEntry>(api_[kSlotAddSessionConfigEntry]);
    auto create_sess = reinterpret_cast<FnCreateSession>(api_[kSlotCreateSession]);
    auto create_mem = reinterpret_cast<FnCreateCpuMemoryInfo>(api_[kSlotCreateCpuMemoryInfo]);

    if (!check_status(create_env(kOrtLoggingLevelWarning, "HavenVoice", &env_), error)) { unload(); return false; }
    if (!check_status(create_opts(&session_opts_), error)) { unload(); return false; }

    // Empirical sweet spot for Kokoro-82M INT8 on multi-core x86_64: avoid SMT hyperthread contention
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    int threads = (intra_op_threads > 0) ? intra_op_threads : std::clamp(hw / 3, 2, 6);
    if (!check_status(set_exec_mode(session_opts_, 0 /* ORT_SEQUENTIAL */), error)) { unload(); return false; }
    if (!check_status(enable_mem_pattern(session_opts_), error)) { unload(); return false; }
    if (!check_status(enable_cpu_arena(session_opts_), error)) { unload(); return false; }
    if (!check_status(set_intra_threads(session_opts_, threads), error)) { unload(); return false; }
    if (!check_status(set_inter_threads(session_opts_, 1), error)) { unload(); return false; }
    if (!check_status(set_opt(session_opts_, kOrtEnableAll), error)) { unload(); return false; }
    if (add_cfg) {
        // Flush subnormal/denormal float32 values to zero (eliminates Xeon x86 microcode stalls in ISTFT vocoder)
        // Disable busy-spinning so haven-voice coexists smoothly with haven-cpp & haven-diffusion without convoy stalls
        std::string ignore_err;
        check_status(add_cfg(session_opts_, "session.set_denormal_as_zero", "1"), ignore_err);
        check_status(add_cfg(session_opts_, "session.intra_op.allow_spinning", "0"), ignore_err);
    }

#ifdef _WIN32
    std::wstring wpath = model_path.wstring();
    if (!check_status(create_sess(env_, wpath.c_str(), session_opts_, &session_), error)) { unload(); return false; }
#else
    std::string spath = model_path.string();
    if (!check_status(create_sess(env_, spath.c_str(), session_opts_, &session_), error)) { unload(); return false; }
#endif

    if (!check_status(create_mem(kOrtArenaAllocator, kOrtMemTypeDefault, &mem_info_), error)) { unload(); return false; }

    query_io_names();
    return true;
}

bool OrtKokoroSession::run(
    const std::vector<int64_t>& tokens,
    const float* style256,
    float speed,
    std::vector<float>& out_audio,
    std::string& error) {
    std::lock_guard<std::mutex> lk(run_mutex_);
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
    // Enable hardware FTZ (bit 15) + DAZ (bit 6) during inference to prevent denormal stalls
    unsigned int prev_mxcsr = _mm_getcsr();
    _mm_setcsr(prev_mxcsr | 0x8040u);
    struct MxcsrGuard {
        unsigned int saved;
        ~MxcsrGuard() { _mm_setcsr(saved); }
    } mxcsr_guard{prev_mxcsr};
#endif
    if (!session_ || !api_ || !mem_info_) {
        error = "Kokoro ONNX session is not loaded.";
        return false;
    }
    if (tokens.empty() || !style256) {
        error = "Empty tokens or style vector.";
        return false;
    }

    auto create_tensor = reinterpret_cast<FnCreateTensorWithData>(api_[kSlotCreateTensorWithData]);
    auto run_fn = reinterpret_cast<FnRun>(api_[kSlotRun]);
    auto get_shape = reinterpret_cast<FnGetTensorTypeAndShape>(api_[kSlotGetTensorTypeAndShape]);
    auto get_cnt = reinterpret_cast<FnGetTensorShapeElemCount>(api_[kSlotGetTensorShapeElementCount]);
    auto get_data = reinterpret_cast<FnGetTensorMutableData>(api_[kSlotGetTensorMutableData]);
    auto rel_shape = reinterpret_cast<FnReleasePtr>(api_[kSlotReleaseTensorTypeAndShapeInfo]);
    auto rel_val = reinterpret_cast<FnReleasePtr>(api_[kSlotReleaseValue]);

    std::vector<int64_t> tok_copy = tokens;
    float style_copy[256];
    std::memcpy(style_copy, style256, sizeof(style_copy));
    float speed_arr[1] = {std::clamp(speed, 0.5f, 2.0f)};

    int64_t tok_shape[2] = {1, static_cast<int64_t>(tok_copy.size())};
    int64_t style_shape[2] = {1, 256};
    int64_t speed_shape[1] = {1};

    void* v_tok = nullptr;
    void* v_style = nullptr;
    void* v_speed = nullptr;
    void* v_out = nullptr;

    bool ok = true;
    ok = ok && check_status(create_tensor(mem_info_, tok_copy.data(), tok_copy.size() * sizeof(int64_t), tok_shape, 2, kOnnxTypeInt64, &v_tok), error);
    ok = ok && check_status(create_tensor(mem_info_, style_copy, sizeof(style_copy), style_shape, 2, kOnnxTypeFloat, &v_style), error);
    ok = ok && check_status(create_tensor(mem_info_, speed_arr, sizeof(speed_arr), speed_shape, 1, kOnnxTypeFloat, &v_speed), error);

    if (ok) {
        const char* in_names[3] = {tok_input_name_.c_str(), style_input_name_.c_str(), speed_input_name_.c_str()};
        const void* in_vals[3] = {v_tok, v_style, v_speed};
        const char* out_names[1] = {audio_output_name_.c_str()};
        ok = check_status(run_fn(session_, nullptr, in_names, in_vals, 3, out_names, 1, &v_out), error);
    }

    if (ok && v_out) {
        void* shape_info = nullptr;
        if (check_status(get_shape(v_out, &shape_info), error)) {
            size_t count = 0;
            ok = check_status(get_cnt(shape_info, &count), error);
            rel_shape(shape_info);
            if (ok && count > 0) {
                void* out_ptr = nullptr;
                if (check_status(get_data(v_out, &out_ptr), error) && out_ptr) {
                    out_audio.resize(count);
                    std::memcpy(out_audio.data(), out_ptr, count * sizeof(float));
                } else {
                    ok = false;
                }
            }
        } else {
            ok = false;
        }
    }

    if (v_out) rel_val(v_out);
    if (v_speed) rel_val(v_speed);
    if (v_style) rel_val(v_style);
    if (v_tok) rel_val(v_tok);
    return ok;
}

} // namespace haven_voice
