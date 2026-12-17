// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Zero-SDK Dynamic ONNX Runtime C-API (v17 ABI) Piper / VITS Multi-Voice Neural TTS Backend

#include "haven_voice/piper_engine.hpp"
#include "haven_voice/audio_dsp.hpp"
#include "haven_voice/g2p.hpp"
#include "haven_voice/safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define PIPER_ORT_CALL __stdcall
#else
#include <dlfcn.h>
#define PIPER_ORT_CALL
#endif

namespace haven_voice {

namespace {

constexpr uint32_t kOrtApiVer = 17;
constexpr int kOrtLogWarn = 2;
constexpr int kOrtOptAll = 99;
constexpr int kOrtArena = 1;
constexpr int kOrtMemDef = 0;
constexpr int kOnnxF32 = 1;
constexpr int kOnnxI64 = 7;

constexpr size_t kSlotErrMsg = 2;
constexpr size_t kSlotCreateEnv = 3;
constexpr size_t kSlotCreateSession = 7;
constexpr size_t kSlotRun = 9;
constexpr size_t kSlotCreateOpts = 10;
constexpr size_t kSlotSetExecMode = 13;
constexpr size_t kSlotMemPattern = 16;
constexpr size_t kSlotCpuArena = 18;
constexpr size_t kSlotOptLevel = 23;
constexpr size_t kSlotIntraThreads = 24;
constexpr size_t kSlotInterThreads = 25;
constexpr size_t kSlotInCount = 30;
constexpr size_t kSlotInName = 36;
constexpr size_t kSlotOutName = 37;
constexpr size_t kSlotCreateTensor = 49;
constexpr size_t kSlotGetMutable = 51;
constexpr size_t kSlotShapeCount = 64;
constexpr size_t kSlotTypeShape = 65;
constexpr size_t kSlotCpuMemInfo = 69;
constexpr size_t kSlotAllocFree = 76;
constexpr size_t kSlotDefAlloc = 78;
constexpr size_t kSlotRelEnv = 92;
constexpr size_t kSlotRelStatus = 93;
constexpr size_t kSlotRelMemInfo = 94;
constexpr size_t kSlotRelSession = 95;
constexpr size_t kSlotRelValue = 96;
constexpr size_t kSlotRelTypeShape = 99;
constexpr size_t kSlotRelOpts = 100;

struct OrtApiBaseRaw {
    void** (PIPER_ORT_CALL *GetApi)(uint32_t version);
    const char* (PIPER_ORT_CALL *GetVersionString)();
};
using FnGetBase = const OrtApiBaseRaw* (PIPER_ORT_CALL *)();
using FnErrMsg = const char* (PIPER_ORT_CALL *)(const void*);
using FnCreateEnv = void* (PIPER_ORT_CALL *)(int, const char*, void**);
#ifdef _WIN32
using FnCreateSess = void* (PIPER_ORT_CALL *)(const void*, const wchar_t*, const void*, void**);
#else
using FnCreateSess = void* (PIPER_ORT_CALL *)(const void*, const char*, const void*, void**);
#endif
using FnCreateOpts = void* (PIPER_ORT_CALL *)(void**);
using FnSetInt = void* (PIPER_ORT_CALL *)(void*, int);
using FnEnable = void* (PIPER_ORT_CALL *)(void*);
using FnIoCount = void* (PIPER_ORT_CALL *)(const void*, size_t*);
using FnIoName = void* (PIPER_ORT_CALL *)(const void*, size_t, void*, char**);
using FnDefAlloc = void* (PIPER_ORT_CALL *)(void**);
using FnAllocFree = void* (PIPER_ORT_CALL *)(void*, void*);
using FnCpuMem = void* (PIPER_ORT_CALL *)(int, int, void**);
using FnTensor = void* (PIPER_ORT_CALL *)(const void*, void*, size_t, const int64_t*, size_t, int, void**);
using FnRun = void* (PIPER_ORT_CALL *)(void*, const void*, const char* const*, const void* const*, size_t, const char* const*, size_t, void**);
using FnTypeShape = void* (PIPER_ORT_CALL *)(const void*, void**);
using FnElemCount = void* (PIPER_ORT_CALL *)(const void*, size_t*);
using FnMutData = void* (PIPER_ORT_CALL *)(void*, void**);
using FnRel = void (PIPER_ORT_CALL *)(void*);

std::string lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string get_env_str(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

} // namespace

struct PiperEngine::OrtImpl {
    void* lib = nullptr;
    void** api = nullptr;
    void* env = nullptr;
    void* mem_info = nullptr;
    std::mutex mtx;
    std::unordered_map<std::string, void*> sessions;
    std::unordered_map<std::string, bool> session_has_sid;
    std::unordered_map<std::string, std::string> session_out_name;

    ~OrtImpl() { cleanup(); }

    void cleanup() {
        std::lock_guard<std::mutex> lk(mtx);
        if (api) {
            auto rel_sess = reinterpret_cast<FnRel>(api[kSlotRelSession]);
            auto rel_mem = reinterpret_cast<FnRel>(api[kSlotRelMemInfo]);
            auto rel_env = reinterpret_cast<FnRel>(api[kSlotRelEnv]);
            for (auto& [_, s] : sessions) if (s) rel_sess(s);
            sessions.clear();
            if (mem_info) { rel_mem(mem_info); mem_info = nullptr; }
            if (env) { rel_env(env); env = nullptr; }
            api = nullptr;
        }
        if (lib) {
#ifdef _WIN32
            FreeLibrary(static_cast<HMODULE>(lib));
#else
            dlclose(lib);
#endif
            lib = nullptr;
        }
    }

    bool check_st(void* st, std::string& err) const {
        if (!st) return true;
        auto msg_fn = reinterpret_cast<FnErrMsg>(api[kSlotErrMsg]);
        auto rel_st = reinterpret_cast<FnRel>(api[kSlotRelStatus]);
        const char* m = msg_fn(st);
        err = m ? std::string("Piper ORT error: ") + m : "Piper ORT unknown error";
        rel_st(st);
        return false;
    }

    bool init_runtime(const std::filesystem::path& ort_path, std::string& err) {
        if (api) return true;
        if (ort_path.empty()) {
            err = "ONNX Runtime library not found for Piper backend.";
            return false;
        }
#ifdef _WIN32
        lib = LoadLibraryW(ort_path.wstring().c_str());
        auto sym = lib ? reinterpret_cast<FnGetBase>(GetProcAddress(static_cast<HMODULE>(lib), "OrtGetApiBase")) : nullptr;
#else
        lib = dlopen(ort_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        auto sym = lib ? reinterpret_cast<FnGetBase>(dlsym(lib, "OrtGetApiBase")) : nullptr;
#endif
        if (!sym) {
            err = "Failed loading OrtGetApiBase from " + ort_path.string();
            return false;
        }
        const OrtApiBaseRaw* base = sym();
        api = base ? base->GetApi(kOrtApiVer) : nullptr;
        if (!api) {
            err = "Failed obtaining ONNX Runtime v17 API for Piper.";
            return false;
        }
        auto create_env = reinterpret_cast<FnCreateEnv>(api[kSlotCreateEnv]);
        auto create_mem = reinterpret_cast<FnCpuMem>(api[kSlotCpuMemInfo]);
        if (!check_st(create_env(kOrtLogWarn, "haven_piper", &env), err)) return false;
        if (!check_st(create_mem(kOrtArena, kOrtMemDef, &mem_info), err)) return false;
        return true;
    }

    void* get_or_load_session(const PiperVoiceConfig& vcfg, int threads, std::string& err) {
        auto it = sessions.find(vcfg.id);
        if (it != sessions.end()) return it->second;

        void* opts = nullptr;
        auto create_opts = reinterpret_cast<FnCreateOpts>(api[kSlotCreateOpts]);
        auto rel_opts = reinterpret_cast<FnRel>(api[kSlotRelOpts]);
        if (!check_st(create_opts(&opts), err)) return nullptr;

        int hw = static_cast<int>(std::thread::hardware_concurrency());
        int n_thr = (threads > 0) ? std::clamp(threads, 1, 16) : std::clamp(hw / 2, 2, 6);
        reinterpret_cast<FnSetInt>(api[kSlotSetExecMode])(opts, 0);
        reinterpret_cast<FnSetInt>(api[kSlotOptLevel])(opts, kOrtOptAll);
        reinterpret_cast<FnSetInt>(api[kSlotIntraThreads])(opts, n_thr);
        reinterpret_cast<FnSetInt>(api[kSlotInterThreads])(opts, 1);
        reinterpret_cast<FnEnable>(api[kSlotMemPattern])(opts);
        reinterpret_cast<FnEnable>(api[kSlotCpuArena])(opts);

        void* sess = nullptr;
        auto create_sess = reinterpret_cast<FnCreateSess>(api[kSlotCreateSession]);
#ifdef _WIN32
        void* st = create_sess(env, vcfg.onnx_path.wstring().c_str(), opts, &sess);
#else
        void* st = create_sess(env, vcfg.onnx_path.c_str(), opts, &sess);
#endif
        rel_opts(opts);
        if (!check_st(st, err) || !sess) return nullptr;

        // Inspect input/output names for optional `sid`
        bool has_sid = false;
        std::string out_name = "output";
        void* alloc = nullptr;
        if (check_st(reinterpret_cast<FnDefAlloc>(api[kSlotDefAlloc])(&alloc), err) && alloc) {
            size_t in_cnt = 0;
            if (check_st(reinterpret_cast<FnIoCount>(api[kSlotInCount])(sess, &in_cnt), err)) {
                for (size_t i = 0; i < in_cnt; ++i) {
                    char* nm = nullptr;
                    if (check_st(reinterpret_cast<FnIoName>(api[kSlotInName])(sess, i, alloc, &nm), err) && nm) {
                        if (std::string(nm) == "sid") has_sid = true;
                        reinterpret_cast<FnAllocFree>(api[kSlotAllocFree])(alloc, nm);
                    }
                }
            }
            char* onm = nullptr;
            if (check_st(reinterpret_cast<FnIoName>(api[kSlotOutName])(sess, 0, alloc, &onm), err) && onm) {
                out_name = onm;
                reinterpret_cast<FnAllocFree>(api[kSlotAllocFree])(alloc, onm);
            }
        }
        sessions[vcfg.id] = sess;
        session_has_sid[vcfg.id] = has_sid;
        session_out_name[vcfg.id] = out_name;
        return sess;
    }
};

PiperEngine::PiperEngine() : ort_(std::make_unique<OrtImpl>()) {}
PiperEngine::~PiperEngine() = default;

std::filesystem::path PiperEngine::discover_piper_dir(const std::filesystem::path& override_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!override_dir.empty() && fs::is_directory(override_dir, ec)) return override_dir;

    std::vector<fs::path> cands;
    std::string env_dir = get_env_str("HAVEN_VOICE_PIPER_DIR");
    if (!env_dir.empty()) cands.emplace_back(env_dir);
#ifdef _WIN32
    std::string home = get_env_str("USERPROFILE");
#else
    std::string home = get_env_str("HOME");
#endif
    if (!home.empty()) {
        fs::path hp(home);
        cands.push_back(hp / "HavenSuite" / "models" / "voices" / "piper");
        cands.push_back(hp / "HavenSuite" / "models" / "piper");
    }
    cands.push_back(fs::current_path() / "models" / "piper");

    for (const auto& c : cands) {
        if (fs::is_directory(c, ec)) return c;
    }
    return {};
}

size_t PiperEngine::scan_dir(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (dir.empty() || !fs::is_directory(dir, ec)) return 0;

    size_t added = 0;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        std::string fname = entry.path().filename().string();
        if (fname.size() <= 5 || lower_ascii(fname.substr(fname.size() - 5)) != ".onnx") continue;
        if (lower_ascii(fname).find("kokoro") != std::string::npos) continue;

        fs::path json_p = entry.path().string() + ".json";
        if (!fs::is_regular_file(json_p, ec)) continue;

        JsonVal cfg;
        std::string jerr;
        if (!parse_json_file(json_p, cfg, jerr) || !cfg.is_object()) continue;
        const JsonVal* pmap = cfg.get("phoneme_id_map");
        if (!pmap || !pmap->is_object()) continue;

        PiperVoiceConfig vc;
        vc.id = entry.path().stem().string();
        vc.onnx_path = entry.path();
        vc.json_path = json_p;
        if (const JsonVal* aud = cfg.get("audio"); aud && aud->is_object()) {
            vc.sample_rate = static_cast<int>(aud->integer("sample_rate", 22050));
        }
        vc.num_speakers = static_cast<int>(cfg.integer("num_speakers", 1));
        if (const JsonVal* inf = cfg.get("inference"); inf && inf->is_object()) {
            vc.noise_scale = static_cast<float>(inf->num("noise_scale", 0.667));
            vc.length_scale = static_cast<float>(inf->num("length_scale", 1.0));
            vc.noise_w = static_cast<float>(inf->num("noise_w", 0.8));
        }
        for (const auto& [sym, arr] : pmap->oval) {
            if (!arr.is_array()) continue;
            std::vector<int64_t> ids;
            for (const auto& item : arr.aval) {
                if (item.is_number()) ids.push_back(static_cast<int64_t>(item.nval));
            }
            if (!ids.empty()) vc.phoneme_id_map[sym] = std::move(ids);
        }
        if (!vc.phoneme_id_map.empty()) {
            lower_index_[lower_ascii(vc.id)] = vc.id;
            voices_[vc.id] = std::move(vc);
            added++;
        }
    }
    return added;
}

bool PiperEngine::initialize(
    const std::filesystem::path& ort_library_path,
    const std::filesystem::path& piper_dir,
    int threads,
    std::string& error) {
    ort_path_ = ort_library_path;
    piper_dir_ = discover_piper_dir(piper_dir);
    threads_ = threads;
    voices_.clear();
    lower_index_.clear();
    if (piper_dir_.empty()) {
        error = "No Piper directory configured or found.";
        return false;
    }
    if (scan_dir(piper_dir_) == 0) {
        error = "No Piper *.onnx + *.onnx.json voice packs found in " + piper_dir_.string();
        return false;
    }
    if (!ort_->init_runtime(ort_path_, error)) {
        voices_.clear();
        lower_index_.clear();
        return false;
    }
    return true;
}

void PiperEngine::reload_voices() {
    if (!piper_dir_.empty()) scan_dir(piper_dir_);
}

std::string PiperEngine::resolve_voice_key(const std::string& voice_name) const {
    if (voices_.empty()) return {};
    std::string q = voice_name;
    if (q.rfind("piper:", 0) == 0 || q.rfind("PIPER:", 0) == 0) q = q.substr(6);
    if (voices_.count(q)) return q;
    auto it = lower_index_.find(lower_ascii(q));
    return (it != lower_index_.end()) ? it->second : std::string();
}

bool PiperEngine::has_voice(const std::string& voice_name) const {
    return !resolve_voice_key(voice_name).empty();
}

std::vector<VoiceDescriptor> PiperEngine::list_voices() const {
    std::vector<VoiceDescriptor> out;
    out.reserve(voices_.size());
    for (const auto& [id, vc] : voices_) {
        VoiceDescriptor d;
        d.id = "piper:" + id;
        d.name = id;
        d.engine = "piper";
        d.recipe = id;
        d.notes = "Piper VITS ONNX (" + std::to_string(vc.sample_rate) + " Hz)";
        out.push_back(std::move(d));
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
    return out;
}

std::vector<int64_t> PiperEngine::text_to_piper_ids(const std::string& text, const PiperVoiceConfig& vcfg) {
    // Convert English text to IPA via Haven Voice's 124,911-word CMUdict + G2P, then map to Piper phoneme_id_map
    auto enc = encode_kokoro_tokens(text);
    const std::string& ipa = enc.ipa;

    auto push_sym = [&](std::vector<int64_t>& dst, const std::string& sym) {
        auto it = vcfg.phoneme_id_map.find(sym);
        if (it != vcfg.phoneme_id_map.end()) {
            dst.insert(dst.end(), it->second.begin(), it->second.end());
            return true;
        }
        return false;
    };

    std::vector<int64_t> ids;
    push_sym(ids, "^"); // BOS
    auto pad_it = vcfg.phoneme_id_map.find("_");

    // Translate Kokoro Misaki shorthand diphthongs back to standard IPA for Piper
    auto expand_misaki = [](const std::string& ch) -> std::string {
        if (ch == "A") return "e\xC9\xAA";
        if (ch == "I") return "a\xC9\xAA";
        if (ch == "O") return "o\xCA\x8A";
        if (ch == "W") return "a\xCA\x8A";
        if (ch == "Y") return "\xC9\x94\xC9\xAA";
        if (ch == "Q") return "\xC9\x99\xCA\x8A";
        return ch;
    };

    for (size_t i = 0; i < ipa.size();) {
        unsigned char c = static_cast<unsigned char>(ipa[i]);
        size_t len = 1;
        if ((c & 0xE0u) == 0xC0u) len = 2;
        else if ((c & 0xF0u) == 0xE0u) len = 3;
        else if ((c & 0xF8u) == 0xF0u) len = 4;
        len = std::min(len, ipa.size() - i);
        std::string sym = expand_misaki(ipa.substr(i, len));
        i += len;

        for (size_t j = 0; j < sym.size();) {
            unsigned char sc = static_cast<unsigned char>(sym[j]);
            size_t slen = 1;
            if ((sc & 0xE0u) == 0xC0u) slen = 2;
            else if ((sc & 0xF0u) == 0xE0u) slen = 3;
            else if ((sc & 0xF8u) == 0xF0u) slen = 4;
            slen = std::min(slen, sym.size() - j);
            std::string atom = sym.substr(j, slen);
            j += slen;
            if (push_sym(ids, atom) && pad_it != vcfg.phoneme_id_map.end()) {
                ids.insert(ids.end(), pad_it->second.begin(), pad_it->second.end());
            }
        }
    }
    push_sym(ids, "$"); // EOS
    return ids;
}

std::vector<float> PiperEngine::resample_to_24k(const std::vector<float>& src, int src_sr) {
    if (src.empty() || src_sr <= 0 || src_sr == kOutputSampleRate) return src;
    const double ratio = static_cast<double>(src_sr) / static_cast<double>(kOutputSampleRate);
    const size_t out_n = static_cast<size_t>(std::llround(static_cast<double>(src.size()) / ratio));
    std::vector<float> dst(out_n, 0.0f);
    for (size_t i = 0; i < out_n; ++i) {
        double pos = static_cast<double>(i) * ratio;
        size_t idx = static_cast<size_t>(pos);
        float frac = static_cast<float>(pos - static_cast<double>(idx));
        float s0 = src[std::min(idx, src.size() - 1)];
        float s1 = src[std::min(idx + 1, src.size() - 1)];
        dst[i] = s0 + (s1 - s0) * frac;
    }
    return dst;
}

PiperSynthesisResult PiperEngine::synthesize(const PiperSynthesisRequest& req) {
    PiperSynthesisResult res;
    if (voices_.empty()) {
        res.error = "No Piper ONNX voices are loaded.";
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::string key = resolve_voice_key(req.voice);
    if (key.empty()) key = voices_.begin()->first;
    const auto& vcfg = voices_.at(key);
    res.resolved_voice = key;
    res.native_sample_rate = vcfg.sample_rate;

    std::string clean = req.sanitize_rp_text ? sanitize_spoken_text(req.text) : req.text;
    if (clean.empty()) {
        res.error = "Input text is empty after sanitization.";
        return res;
    }
    auto sents = split_sentences(clean, 240);
    if (sents.empty()) {
        res.error = "No speakable sentences found.";
        return res;
    }

    std::lock_guard<std::mutex> lk(ort_->mtx);
    void* sess = ort_->get_or_load_session(vcfg, threads_, res.error);
    if (!sess) return res;

    const bool has_sid = ort_->session_has_sid[vcfg.id];
    const std::string& out_name = ort_->session_out_name[vcfg.id];

    auto create_tensor = reinterpret_cast<FnTensor>(ort_->api[kSlotCreateTensor]);
    auto run_fn = reinterpret_cast<FnRun>(ort_->api[kSlotRun]);
    auto rel_val = reinterpret_cast<FnRel>(ort_->api[kSlotRelValue]);
    auto get_ts = reinterpret_cast<FnTypeShape>(ort_->api[kSlotTypeShape]);
    auto get_cnt = reinterpret_cast<FnElemCount>(ort_->api[kSlotShapeCount]);
    auto rel_ts = reinterpret_cast<FnRel>(ort_->api[kSlotRelTypeShape]);
    auto get_mut = reinterpret_cast<FnMutData>(ort_->api[kSlotGetMutable]);

    std::vector<float> full_pcm;
    for (const auto& sent : sents) {
        auto ids = text_to_piper_ids(sent, vcfg);
        if (ids.size() <= 2) continue;
        int64_t len_val = static_cast<int64_t>(ids.size());
        float speed = std::clamp(req.speed, 0.5f, 2.0f);
        float scales[3] = {vcfg.noise_scale, vcfg.length_scale / speed, vcfg.noise_w};
        int64_t sid_val = static_cast<int64_t>(std::clamp(req.speaker_id, 0, std::max(0, vcfg.num_speakers - 1)));

        int64_t in_shape[2] = {1, len_val};
        int64_t len_shape[1] = {1};
        int64_t sc_shape[1] = {3};

        void* t_in = nullptr;
        void* t_len = nullptr;
        void* t_sc = nullptr;
        void* t_sid = nullptr;
        void* t_out = nullptr;

        bool ok = ort_->check_st(create_tensor(ort_->mem_info, ids.data(), ids.size() * sizeof(int64_t), in_shape, 2, kOnnxI64, &t_in), res.error) &&
                  ort_->check_st(create_tensor(ort_->mem_info, &len_val, sizeof(int64_t), len_shape, 1, kOnnxI64, &t_len), res.error) &&
                  ort_->check_st(create_tensor(ort_->mem_info, scales, sizeof(scales), sc_shape, 1, kOnnxF32, &t_sc), res.error);
        if (ok && has_sid) {
            ok = ort_->check_st(create_tensor(ort_->mem_info, &sid_val, sizeof(int64_t), len_shape, 1, kOnnxI64, &t_sid), res.error);
        }

        if (ok) {
            const char* in_names[4] = {"input", "input_lengths", "scales", "sid"};
            const void* in_vals[4] = {t_in, t_len, t_sc, t_sid};
            const char* out_names[1] = {out_name.c_str()};
            ok = ort_->check_st(run_fn(sess, nullptr, in_names, in_vals, has_sid ? 4 : 3, out_names, 1, &t_out), res.error);
        }

        if (ok && t_out) {
            void* ts = nullptr;
            size_t cnt = 0;
            void* raw = nullptr;
            if (ort_->check_st(get_ts(t_out, &ts), res.error) &&
                ort_->check_st(get_cnt(ts, &cnt), res.error) &&
                ort_->check_st(get_mut(t_out, &raw), res.error) && raw && cnt > 0) {
                std::vector<float> native(static_cast<const float*>(raw), static_cast<const float*>(raw) + cnt);
                auto pcm24 = resample_to_24k(native, vcfg.sample_rate);
                trim_silence(pcm24, kOutputSampleRate, 0.003f);
                apply_edge_fades(pcm24, 96);
                if (!pcm24.empty()) {
                    if (!full_pcm.empty()) full_pcm.insert(full_pcm.end(), static_cast<size_t>(kOutputSampleRate * 0.16), 0.0f);
                    full_pcm.insert(full_pcm.end(), pcm24.begin(), pcm24.end());
                }
            }
            if (ts) rel_ts(ts);
        }

        if (t_out) rel_val(t_out);
        if (t_sid) rel_val(t_sid);
        if (t_sc) rel_val(t_sc);
        if (t_len) rel_val(t_len);
        if (t_in) rel_val(t_in);
        if (!ok) return res;
    }

    if (full_pcm.empty()) {
        res.error = "Piper synthesized zero audio samples.";
        return res;
    }
    const auto t1 = std::chrono::steady_clock::now();
    res.ok = true;
    res.pcm_24k = std::move(full_pcm);
    res.elapsed_ms = std::chrono::duration<double>(t1 - t0).count() * 1000.0;
    res.audio_sec = static_cast<double>(res.pcm_24k.size()) / static_cast<double>(kOutputSampleRate);
    return res;
}

} // namespace haven_voice
