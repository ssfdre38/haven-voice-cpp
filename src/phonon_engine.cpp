// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// Clean-Room ISO C++20 + AVX2/FMA Gradium Phonon Neural Speech Engine (Zero MLX / Zero Python)

#include "haven_voice/phonon_engine.hpp"
#include "haven_voice/audio_dsp.hpp"
#include "haven_voice/g2p.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <random>
#include <sstream>
#include <thread>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace haven_voice {

namespace {

// ---------------------------------------------------------------------------
// Zero-dependency lightweight C++20 ThreadPool for parallel AVX2 GEMM / Conv
// ---------------------------------------------------------------------------
class CpuPool {
public:
    explicit CpuPool(int n_threads) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (hw <= 0) hw = 4;
        int want = (n_threads > 0) ? std::clamp(n_threads, 1, 16) : std::clamp(hw / 2, 2, 8);
        num_threads_ = want;
        if (want > 1) {
            workers_.reserve(static_cast<size_t>(want - 1));
            for (int i = 1; i < want; ++i) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        }
    }

    ~CpuPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int threads() const { return num_threads_; }

    // Runs fn(start, end) across [0, total) in parallel chunks.
    template <typename Fn>
    void parallel_for(int total, int min_chunk, Fn&& fn) {
        if (total <= 0) return;
        if (num_threads_ <= 1 || total <= min_chunk) {
            fn(0, total);
            return;
        }
        const int max_tasks = std::min(num_threads_, (total + min_chunk - 1) / min_chunk);
        if (max_tasks <= 1) {
            fn(0, total);
            return;
        }

        const int chunk = (total + max_tasks - 1) / max_tasks;
        std::atomic<int> remaining{max_tasks - 1};
        {
            std::lock_guard<std::mutex> lk(mtx_);
            for (int t = 1; t < max_tasks; ++t) {
                int s = t * chunk;
                int e = std::min(total, s + chunk);
                if (s >= e) {
                    remaining.fetch_sub(1, std::memory_order_relaxed);
                    continue;
                }
                tasks_.push([s, e, &fn, &remaining]() {
                    fn(s, e);
                    remaining.fetch_sub(1, std::memory_order_release);
                });
            }
        }
        cv_.notify_all();

        // Main thread runs chunk 0
        fn(0, std::min(total, chunk));

        // Help drain queue / spin-yield until workers finish
        while (remaining.load(std::memory_order_acquire) > 0) {
            std::function<void()> job;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (!tasks_.empty()) {
                    job = std::move(tasks_.front());
                    tasks_.pop();
                }
            }
            if (job) job();
            else std::this_thread::yield();
        }
    }

private:
    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::queue<std::function<void()>> tasks_;
    bool stop_ = false;

    void worker_loop() {
        while (true) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [this]() { return stop_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) return;
                job = std::move(tasks_.front());
                tasks_.pop();
            }
            if (job) job();
        }
    }
};

// ---------------------------------------------------------------------------
// AVX2 / FMA Bare-Metal Math Primitives (F32)
// ---------------------------------------------------------------------------
inline float dot_f32(const float* a, const float* b, int n) noexcept {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float res = _mm_cvtss_f32(sum);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
#else
    float res = 0.0f;
    for (int i = 0; i < n; ++i) res += a[i] * b[i];
    return res;
#endif
}

inline void axpy_f32(float* dst, const float* src, float alpha, int n) noexcept {
#if defined(__AVX2__)
    __m256 va = _mm256_set1_ps(alpha);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 s = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(s, va, d));
    }
    for (; i < n; ++i) dst[i] += src[i] * alpha;
#else
    for (int i = 0; i < n; ++i) dst[i] += src[i] * alpha;
#endif
}

// Y[T, Out] = X[T, In] @ W[Out, In]^T + bias[Out] (optional)
void linear_f32(
    CpuPool& pool,
    const float* x,
    int T,
    int In,
    const float* w,
    const float* bias,
    int Out,
    float* y) {
    if (T == 1) {
        // 4-row unrolled SGEMV parallelized across output rows
        pool.parallel_for(Out, 64, [&](int r0, int r1) {
            int o = r0;
#if defined(__AVX2__)
            for (; o + 4 <= r1; o += 4) {
                const float* w0 = w + static_cast<size_t>(o + 0) * In;
                const float* w1 = w + static_cast<size_t>(o + 1) * In;
                const float* w2 = w + static_cast<size_t>(o + 2) * In;
                const float* w3 = w + static_cast<size_t>(o + 3) * In;
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                int k = 0;
                for (; k + 8 <= In; k += 8) {
                    __m256 xv = _mm256_loadu_ps(x + k);
                    a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w0 + k), a0);
                    a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w1 + k), a1);
                    a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w2 + k), a2);
                    a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w3 + k), a3);
                }
                auto hsum = [](__m256 v) {
                    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                    s = _mm_hadd_ps(s, s);
                    s = _mm_hadd_ps(s, s);
                    return _mm_cvtss_f32(s);
                };
                float s0 = hsum(a0), s1 = hsum(a1), s2 = hsum(a2), s3 = hsum(a3);
                for (; k < In; ++k) {
                    float xv = x[k];
                    s0 += xv * w0[k];
                    s1 += xv * w1[k];
                    s2 += xv * w2[k];
                    s3 += xv * w3[k];
                }
                if (bias) {
                    y[o + 0] = s0 + bias[o + 0];
                    y[o + 1] = s1 + bias[o + 1];
                    y[o + 2] = s2 + bias[o + 2];
                    y[o + 3] = s3 + bias[o + 3];
                } else {
                    y[o + 0] = s0;
                    y[o + 1] = s1;
                    y[o + 2] = s2;
                    y[o + 3] = s3;
                }
            }
#endif
            for (; o < r1; ++o) {
                float s = dot_f32(x, w + static_cast<size_t>(o) * In, In);
                y[o] = bias ? (s + bias[o]) : s;
            }
        });
        return;
    }

    // Batched T > 1: parallelize over whichever dimension is larger
    if (T >= Out) {
        pool.parallel_for(T, 8, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const float* xt = x + static_cast<size_t>(t) * In;
                float* yt = y + static_cast<size_t>(t) * Out;
                for (int o = 0; o < Out; ++o) {
                    float s = dot_f32(xt, w + static_cast<size_t>(o) * In, In);
                    yt[o] = bias ? (s + bias[o]) : s;
                }
            }
        });
    } else {
        pool.parallel_for(Out, 32, [&](int r0, int r1) {
            for (int t = 0; t < T; ++t) {
                const float* xt = x + static_cast<size_t>(t) * In;
                float* yt = y + static_cast<size_t>(t) * Out;
                int o = r0;
#if defined(__AVX2__)
                for (; o + 4 <= r1; o += 4) {
                    const float* w0 = w + static_cast<size_t>(o + 0) * In;
                    const float* w1 = w + static_cast<size_t>(o + 1) * In;
                    const float* w2 = w + static_cast<size_t>(o + 2) * In;
                    const float* w3 = w + static_cast<size_t>(o + 3) * In;
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps();
                    __m256 a3 = _mm256_setzero_ps();
                    int k = 0;
                    for (; k + 8 <= In; k += 8) {
                        __m256 xv = _mm256_loadu_ps(xt + k);
                        a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w0 + k), a0);
                        a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w1 + k), a1);
                        a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w2 + k), a2);
                        a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w3 + k), a3);
                    }
                    auto hsum = [](__m256 v) {
                        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                        s = _mm_hadd_ps(s, s);
                        s = _mm_hadd_ps(s, s);
                        return _mm_cvtss_f32(s);
                    };
                    float s0 = hsum(a0), s1 = hsum(a1), s2 = hsum(a2), s3 = hsum(a3);
                    for (; k < In; ++k) {
                        float xv = xt[k];
                        s0 += xv * w0[k];
                        s1 += xv * w1[k];
                        s2 += xv * w2[k];
                        s3 += xv * w3[k];
                    }
                    if (bias) {
                        yt[o + 0] = s0 + bias[o + 0];
                        yt[o + 1] = s1 + bias[o + 1];
                        yt[o + 2] = s2 + bias[o + 2];
                        yt[o + 3] = s3 + bias[o + 3];
                    } else {
                        yt[o + 0] = s0;
                        yt[o + 1] = s1;
                        yt[o + 2] = s2;
                        yt[o + 3] = s3;
                    }
                }
#endif
                for (; o < r1; ++o) {
                    float s = dot_f32(xt, w + static_cast<size_t>(o) * In, In);
                    yt[o] = bias ? (s + bias[o]) : s;
                }
            }
        });
    }
}

void layer_norm_f32(const float* x, int T, int D, const float* w, const float* b, float eps, float* y) {
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * D;
        float* yt = y + static_cast<size_t>(t) * D;
        double sum = 0.0;
        for (int i = 0; i < D; ++i) sum += xt[i];
        float mean = static_cast<float>(sum / static_cast<double>(D));
        double var_sum = 0.0;
        for (int i = 0; i < D; ++i) {
            double d = static_cast<double>(xt[i]) - static_cast<double>(mean);
            var_sum += d * d;
        }
        float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(D)) + eps);
        if (w && b) {
            for (int i = 0; i < D; ++i) yt[i] = (xt[i] - mean) * inv_std * w[i] + b[i];
        } else if (w) {
            for (int i = 0; i < D; ++i) yt[i] = (xt[i] - mean) * inv_std * w[i];
        } else {
            for (int i = 0; i < D; ++i) yt[i] = (xt[i] - mean) * inv_std;
        }
    }
}

void rms_norm_f32(const float* x, int D, const float* alpha, float eps, float* y) {
    double sq = 0.0;
    for (int i = 0; i < D; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * alpha[i] * inv_rms;
}

inline float gelu_erf(float x) noexcept {
    static constexpr float kInvSqrt2 = 0.7071067811865475244f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float elu_fn(float x) noexcept {
    return (x > 0.0f) ? x : (std::exp(x) - 1.0f);
}

// Interleaved RoPE (MLX traditional=true): rotates adjacent pairs (2i, 2i+1).
void apply_rope_interleaved(float* vec, int hd, int pos, const std::vector<float>& inv_freq) noexcept {
    const int half = hd / 2;
    const float p = static_cast<float>(pos);
    for (int i = 0; i < half; ++i) {
        float ang = p * inv_freq[static_cast<size_t>(i)];
        float c = std::cos(ang);
        float s = std::sin(ang);
        float x0 = vec[2 * i];
        float x1 = vec[2 * i + 1];
        vec[2 * i]     = x0 * c - x1 * s;
        vec[2 * i + 1] = x0 * s + x1 * c;
    }
}

std::string fold_voice_name(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(std::tolower(c)));
            i++;
        } else {
            // Decode UTF-8 rune and fold common Latin diacritics (é->e, ã->a, etc.)
            uint32_t cp = 0;
            size_t len = 1;
            if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) {
                cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
                len = 2;
            } else if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) {
                cp = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
                len = 3;
            } else if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) {
                cp = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
                len = 4;
            }
            char folded = 0;
            if ((cp >= 0xC0 && cp <= 0xC5) || (cp >= 0xE0 && cp <= 0xE5)) folded = 'a';
            else if (cp == 0xC7 || cp == 0xE7) folded = 'c';
            else if ((cp >= 0xC8 && cp <= 0xCB) || (cp >= 0xE8 && cp <= 0xEB)) folded = 'e';
            else if ((cp >= 0xCC && cp <= 0xCF) || (cp >= 0xEC && cp <= 0xEF)) folded = 'i';
            else if (cp == 0xD1 || cp == 0xF1) folded = 'n';
            else if ((cp >= 0xD2 && cp <= 0xD6) || cp == 0xD8 || (cp >= 0xF2 && cp <= 0xF6) || cp == 0xF8) folded = 'o';
            else if ((cp >= 0xD9 && cp <= 0xDC) || (cp >= 0xF9 && cp <= 0xFC)) folded = 'u';
            else if (cp == 0xDD || cp == 0xFD || cp == 0xFF) folded = 'y';
            if (folded) out.push_back(folded);
            else out.append(s, i, len);
            i += len;
        }
    }
    return out;
}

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

std::string get_env_str(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

// Simple high-quality pitch-preserving WSOLA time-scale when speed != 1.0f
std::vector<float> time_stretch_wsola(const std::vector<float>& in, float speed, int sr) {
    if (in.empty() || std::fabs(speed - 1.0f) < 0.02f) return in;
    speed = std::clamp(speed, 0.5f, 2.0f);
    const int win = sr / 40;      // 25 ms = 600 samples @ 24kHz
    const int ha = win / 2;       // 50% Hann overlap = 300 samples
    const int search = win / 4;   // +-150 samples cross-correlation search
    if (static_cast<int>(in.size()) < win * 2) return in;

    std::vector<float> hann(static_cast<size_t>(win));
    for (int i = 0; i < win; ++i) {
        hann[static_cast<size_t>(i)] = 0.5f * (1.0f - std::cos(2.0f * 3.1415926535f * static_cast<float>(i) / static_cast<float>(win)));
    }

    const size_t est_out = static_cast<size_t>(static_cast<double>(in.size()) / static_cast<double>(speed)) + static_cast<size_t>(win) * 2;
    std::vector<float> out(est_out, 0.0f);
    std::vector<float> norm(est_out, 0.0f);

    double in_pos = 0.0;
    size_t out_pos = 0;
    int prev_in = 0;

    while (static_cast<int>(in_pos) + win <= static_cast<int>(in.size())) {
        int nominal = static_cast<int>(std::llround(in_pos));
        int best_pos = nominal;
        if (out_pos > 0 && prev_in + ha + win <= static_cast<int>(in.size())) {
            int ref_pos = prev_in + ha;
            int lo = std::max(0, nominal - search);
            int hi = std::min(static_cast<int>(in.size()) - win, nominal + search);
            float best_corr = -1e30f;
            for (int cand = lo; cand <= hi; cand += 2) {
                float c = dot_f32(in.data() + ref_pos, in.data() + cand, ha);
                if (c > best_corr) {
                    best_corr = c;
                    best_pos = cand;
                }
            }
        }
        if (out_pos + static_cast<size_t>(win) > out.size()) {
            out.resize(out_pos + static_cast<size_t>(win) * 2, 0.0f);
            norm.resize(out.size(), 0.0f);
        }
        for (int i = 0; i < win; ++i) {
            float w = hann[static_cast<size_t>(i)];
            out[out_pos + static_cast<size_t>(i)] += in[static_cast<size_t>(best_pos + i)] * w;
            norm[out_pos + static_cast<size_t>(i)] += w;
        }
        prev_in = best_pos;
        out_pos += static_cast<size_t>(ha);
        in_pos += static_cast<double>(ha) * static_cast<double>(speed);
    }

    const size_t final_len = std::min(out.size(), out_pos + static_cast<size_t>(ha));
    out.resize(final_len);
    for (size_t i = 0; i < final_len; ++i) {
        if (norm[i] > 1e-4f) out[i] /= norm[i];
    }
    return out;
}

} // namespace

// ===========================================================================
// Phonon Unigram SentencePiece Tokenizer + Text Normalization
// ===========================================================================
bool PhononUnigramTokenizer::load_from_json_text(const std::string& json_text, std::string& error) {
    JsonVal root;
    if (!parse_json(json_text, root, error)) return false;

    const JsonVal* model = root.get("model");
    if (!model || !model->is_object()) {
        error = "tokenizer.json missing 'model' object";
        return false;
    }
    if (model->str("type") != "Unigram") {
        error = "Unsupported Phonon tokenizer type: " + model->str("type");
        return false;
    }
    const JsonVal* vocab = model->get("vocab");
    if (!vocab || !vocab->is_array() || vocab->aval.empty()) {
        error = "tokenizer.json missing non-empty 'model.vocab'";
        return false;
    }

    unk_id_ = static_cast<int32_t>(model->integer("unk_id", 0));
    if (unk_id_ < 0 || static_cast<size_t>(unk_id_) >= vocab->aval.size()) {
        error = "tokenizer.json invalid unk_id";
        return false;
    }

    pieces_.clear();
    scores_.clear();
    piece_bytes_.clear();
    ids_.clear();
    specials_.clear();
    byte_ids_.fill(-1);
    max_piece_len_ = 0;
    double min_score = std::numeric_limits<double>::infinity();

    pieces_.reserve(vocab->aval.size());
    scores_.reserve(vocab->aval.size());
    piece_bytes_.reserve(vocab->aval.size());
    special_ids_.assign(vocab->aval.size(), false);

    for (size_t i = 0; i < vocab->aval.size(); ++i) {
        const JsonVal& entry = vocab->aval[i];
        if (!entry.is_array() || entry.aval.size() != 2 || !entry.aval[0].is_string() || !entry.aval[1].is_number()) {
            error = "Malformed tokenizer vocab entry at index " + std::to_string(i);
            return false;
        }
        const std::string& piece = entry.aval[0].sval;
        double score = entry.aval[1].nval;
        int b = -1;
        if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>') {
            char* endp = nullptr;
            unsigned long v = std::strtoul(piece.c_str() + 3, &endp, 16);
            if (endp == piece.c_str() + 5 && v < 256) {
                b = static_cast<int>(v);
                byte_ids_[static_cast<size_t>(b)] = static_cast<int32_t>(i);
            }
        }
        pieces_.push_back(piece);
        scores_.push_back(score);
        piece_bytes_.push_back(b);
        ids_[piece] = static_cast<int32_t>(i);
        max_piece_len_ = std::max(max_piece_len_, piece.size());
        min_score = std::min(min_score, score);
    }
    unk_score_ = min_score - 10.0;

    if (const JsonVal* added = root.get("added_tokens"); added && added->is_array()) {
        for (const auto& tok : added->aval) {
            if (!tok.is_object()) continue;
            SpecialToken st;
            st.id = static_cast<int32_t>(tok.integer("id", -1));
            st.content = tok.str("content");
            st.special = tok.boolean("special", false);
            if (!st.content.empty() && st.id >= 0 && static_cast<size_t>(st.id) < pieces_.size()) {
                specials_.push_back(st);
                special_ids_[static_cast<size_t>(st.id)] = st.special;
            }
        }
    }
    return true;
}

static size_t utf8_char_len(unsigned char c) noexcept {
    if ((c & 0x80u) == 0) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

void PhononUnigramTokenizer::encode_word(const std::string& s, std::vector<int32_t>& out) const {
    const size_t n = s.size();
    if (n == 0) return;

    std::vector<double> best(n + 1, -1e300);
    std::vector<int> from(n + 1, -1);
    std::vector<int32_t> tok(n + 1, unk_id_);
    best[0] = 0.0;

    for (size_t i = 0; i < n;) {
        size_t step = std::min(utf8_char_len(static_cast<unsigned char>(s[i])), n - i);
        bool matched_single = false;
        size_t max_j = std::min(n, i + max_piece_len_);
        for (size_t j = i + 1; j <= max_j; ++j) {
            auto it = ids_.find(s.substr(i, j - i));
            if (it == ids_.end()) continue;
            int32_t id = it->second;
            double sc = best[i] + scores_[static_cast<size_t>(id)];
            if (from[j] < 0 || sc > best[j]) {
                best[j] = sc;
                from[j] = static_cast<int>(i);
                tok[j] = id;
            }
            if (j - i == step) matched_single = true;
        }
        if (!matched_single) {
            size_t j = i + step;
            double sc = best[i] + unk_score_;
            if (from[j] < 0 || sc > best[j]) {
                best[j] = sc;
                from[j] = static_cast<int>(i);
                tok[j] = unk_id_;
            }
        }
        i += step;
    }

    const size_t start_sz = out.size();
    for (int j = static_cast<int>(n); j > 0 && from[static_cast<size_t>(j)] >= 0; j = from[static_cast<size_t>(j)]) {
        int32_t id = tok[static_cast<size_t>(j)];
        if (id != unk_id_) {
            out.push_back(id);
            continue;
        }
        const size_t mark = out.size();
        for (int k = j - 1; k >= from[static_cast<size_t>(j)]; --k) {
            int32_t bid = byte_ids_[static_cast<unsigned char>(s[static_cast<size_t>(k)])];
            if (bid >= 0) {
                out.push_back(bid);
            } else {
                out.resize(mark);
                out.push_back(unk_id_);
                break;
            }
        }
    }
    std::reverse(out.begin() + static_cast<std::ptrdiff_t>(start_sz), out.end());
}

void PhononUnigramTokenizer::encode_text_segment(const std::string& text, std::vector<int32_t>& out) const {
    static const std::string kMeta = "\xE2\x96\x81"; // U+2581 LOWER ONE EIGHTH BLOCK
    // Replace spaces with metaspace and split on metaspace boundaries, matching SentencePiece Metaspace pre-tokenizer
    std::string cur;
    for (size_t i = 0; i < text.size();) {
        if (text[i] == ' ') {
            encode_word(kMeta + cur, out);
            cur.clear();
            i++;
        } else if (i + 3 <= text.size() && text.compare(i, 3, kMeta) == 0) {
            encode_word(kMeta + cur, out);
            cur.clear();
            i += 3;
        } else {
            cur.push_back(text[i++]);
        }
    }
    encode_word(kMeta + cur, out);
}

std::vector<int32_t> PhononUnigramTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t at = text.size();
        int selected = -1;
        for (size_t i = 0; i < specials_.size(); ++i) {
            size_t found = text.find(specials_[i].content, pos);
            if (found != std::string::npos) {
                if (found < at || (found == at && selected >= 0 &&
                                   specials_[i].content.size() > specials_[static_cast<size_t>(selected)].content.size())) {
                    at = found;
                    selected = static_cast<int>(i);
                }
            }
        }
        if (at > pos) {
            encode_text_segment(text.substr(pos, at - pos), ids);
        }
        if (selected < 0) break;
        ids.push_back(specials_[static_cast<size_t>(selected)].id);
        pos = at + specials_[static_cast<size_t>(selected)].content.size();
    }
    return ids;
}

std::string PhononUnigramTokenizer::decode(const std::vector<int32_t>& ids) const {
    static const std::string kMeta = "\xE2\x96\x81";
    std::string out;
    bool first = true;
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) continue;
        if (special_ids_[static_cast<size_t>(id)]) continue;
        if (piece_bytes_[static_cast<size_t>(id)] >= 0) {
            out.push_back(static_cast<char>(piece_bytes_[static_cast<size_t>(id)]));
            first = false;
            continue;
        }
        std::string piece = pieces_[static_cast<size_t>(id)];
        size_t p = 0;
        while ((p = piece.find(kMeta, p)) != std::string::npos) {
            if (first) {
                piece.erase(p, kMeta.size());
            } else {
                piece.replace(p, kMeta.size(), " ");
                p += 1;
            }
        }
        out += piece;
        first = false;
    }
    return out;
}

std::string PhononUnigramTokenizer::normalize_phonon_text(const std::string& input) {
    // Normalize typographic UTF-8 punctuation to clean ASCII, then apply English tech/number normalization
    std::string folded;
    folded.reserve(input.size() + 32);
    for (size_t i = 0; i < input.size();) {
        unsigned char c = static_cast<unsigned char>(input[i]);
        if (c < 0x80) {
            if (c == '\r' || c == '\n' || c == '\t') folded.push_back(' ');
            else if (c == ';' || c == '(' || c == ')') folded += ", ";
            else if (c >= 0x20) folded.push_back(static_cast<char>(c));
            i++;
            continue;
        }
        // UTF-8 3-byte typography
        if (i + 3 <= input.size() && c == 0xE2) {
            unsigned char b1 = static_cast<unsigned char>(input[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(input[i + 2]);
            if (b1 == 0x80) {
                if (b2 == 0x98 || b2 == 0x99 || b2 == 0x9A || b2 == 0x9B) { folded.push_back('\''); i += 3; continue; }
                if (b2 == 0x9C || b2 == 0x9D || b2 == 0x9E || b2 == 0x9F) { folded.push_back('"'); i += 3; continue; }
                if (b2 == 0x93 || b2 == 0x94 || b2 == 0x95) { folded.push_back(' '); i += 3; continue; }
                if (b2 == 0x90 || b2 == 0x91 || b2 == 0x92) { folded.push_back('-'); i += 3; continue; }
                if (b2 == 0xA6) { folded.push_back('.'); i += 3; continue; }
            }
        }
        size_t len = std::min(utf8_char_len(c), input.size() - i);
        // Keep printable non-emoji Latin/BMP runes, drop 4-byte emojis
        if (len < 4) folded.append(input, i, len);
        else folded.push_back(' ');
        i += len;
    }

    // Reuse Haven Voice's thorough English number/unit/tech normalizer
    std::string norm = normalize_english_text(folded);

    // Strip markdown decoration characters that Phonon reads awkwardly
    std::string out;
    out.reserve(norm.size());
    bool prev_space = true;
    for (char ch : norm) {
        if (ch == '*' || ch == '_' || ch == '`' || ch == '[' || ch == ']' || ch == '{' || ch == '}' || ch == '|' || ch == '~') {
            if (!prev_space) { out.push_back(' '); prev_space = true; }
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(ch))) {
            if (!prev_space) { out.push_back(' '); prev_space = true; }
        } else {
            out.push_back(ch);
            prev_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

bool PhononUnigramTokenizer::prepare_text(const std::string& text, std::string& out_text, int& out_frames_after_eos) {
    std::istringstream iss(text);
    std::vector<std::string> words;
    std::string w;
    while (iss >> w) words.push_back(w);
    if (words.empty()) return false;

    out_frames_after_eos = (words.size() <= 4) ? 3 : 1;
    out_text.clear();
    for (size_t i = 0; i < words.size(); ++i) {
        if (i > 0) out_text.push_back(' ');
        out_text += words[i];
    }
    if (!out_text.empty() && static_cast<unsigned char>(out_text[0]) < 0x80) {
        out_text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(out_text[0])));
    }
    if (!out_text.empty() && std::isalnum(static_cast<unsigned char>(out_text.back()))) {
        out_text.push_back('.');
    }
    return true;
}

size_t PhononUnigramTokenizer::cut_words(const std::vector<std::string>& words, size_t min_side) const {
    std::vector<size_t> ends(words.size(), 0);
    size_t total = 0;
    for (size_t i = 0; i < words.size(); ++i) {
        total += encode(words[i]).size();
        ends[i] = total;
    }
    for (const char* marks : {".!?", ",;:", ""}) {
        size_t best = 0;
        size_t best_dist = total + 1;
        for (size_t i = 0; i + 1 < words.size(); ++i) {
            size_t end = ends[i];
            if (marks[0] != '\0') {
                std::string w = words[i];
                while (!w.empty() && (w.back() == '"' || w.back() == '\'' || w.back() == ')' || w.back() == ']')) w.pop_back();
                if (w.empty() || std::strchr(marks, w.back()) == nullptr || end < min_side || total - end < min_side) {
                    continue;
                }
            }
            size_t right = total - end;
            size_t d = (end > right) ? (end - right) : (right - end);
            if (d < best_dist) {
                best = i + 1;
                best_dist = d;
            }
        }
        if (best != 0) return best;
    }
    return 1;
}

std::vector<std::string> PhononUnigramTokenizer::fit_chunks(std::vector<std::string> chunks, std::string& error) const {
    constexpr size_t kLimit = 200;
    std::reverse(chunks.begin(), chunks.end());
    std::vector<std::string> fitted;
    while (!chunks.empty()) {
        std::string text = std::move(chunks.back());
        chunks.pop_back();
        std::string prep;
        int dummy = 0;
        if (!prepare_text(text, prep, dummy)) continue;
        if (encode(prep).size() <= kLimit) {
            fitted.push_back(std::move(text));
            continue;
        }
        std::istringstream iss(text);
        std::vector<std::string> words;
        std::string w;
        while (iss >> w) words.push_back(w);
        std::string left, right;
        if (words.size() > 1) {
            size_t cut = cut_words(words, kLimit / 4);
            for (size_t i = 0; i < cut; ++i) { if (i) left.push_back(' '); left += words[i]; }
            for (size_t i = cut; i < words.size(); ++i) { if (i > cut) right.push_back(' '); right += words[i]; }
        } else {
            if (text.size() < 2) {
                error = "Text cannot fit Phonon's 200-token chunk limit";
                return {};
            }
            size_t mid = text.size() / 2;
            left = text.substr(0, mid);
            right = text.substr(mid);
        }
        chunks.push_back(std::move(right));
        chunks.push_back(std::move(left));
    }
    return fitted;
}

std::vector<std::string> PhononUnigramTokenizer::split_chunks(const std::string& raw_text, std::string& error) const {
    constexpr size_t kMaxChunkTokens = 50;
    std::string norm = normalize_phonon_text(raw_text);
    std::string prepared;
    int dummy = 0;
    if (!prepare_text(norm, prepared, dummy)) {
        error = "Input text is empty after normalization.";
        return {};
    }

    auto tokens = encode(prepared);
    auto b_ids = encode(".!...?");
    std::unordered_map<int32_t, bool> boundary;
    for (size_t i = 1; i < b_ids.size(); ++i) boundary[b_ids[i]] = true;

    struct Seg { size_t n; std::string text; };
    std::vector<Seg> segs;
    size_t start = 0;
    bool after = false;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (boundary.count(tokens[i])) {
            after = true;
            continue;
        }
        if (after) {
            std::vector<int32_t> slice(tokens.begin() + static_cast<std::ptrdiff_t>(start),
                                       tokens.begin() + static_cast<std::ptrdiff_t>(i));
            segs.push_back({i - start, decode(slice)});
            start = i;
        }
        after = false;
    }
    {
        std::vector<int32_t> slice(tokens.begin() + static_cast<std::ptrdiff_t>(start), tokens.end());
        segs.push_back({tokens.size() - start, decode(slice)});
    }

    std::vector<std::string> chunks;
    std::string cur;
    size_t cur_n = 0;
    for (const auto& s : segs) {
        if (cur.empty()) {
            cur = s.text;
            cur_n = s.n;
        } else if (cur_n + s.n > kMaxChunkTokens) {
            chunks.push_back(cur);
            cur = s.text;
            cur_n = s.n;
        } else {
            cur += " " + s.text;
            cur_n += s.n;
        }
    }
    if (!cur.empty()) chunks.push_back(cur);
    return fit_chunks(std::move(chunks), error);
}

// ===========================================================================
// Phonon Model Weights & Streaming Inference Implementation
// ===========================================================================
struct LinearW {
    int out_dim = 0;
    int in_dim = 0;
    std::vector<float> weight; // [out_dim, in_dim]
    std::vector<float> bias;   // [out_dim] or empty

    bool load(const SafetensorsBundle& b, const std::string& prefix, bool require = true) {
        const TensorF32* w = b.find(prefix + ".weight");
        if (!w || w->ndim() != 2) return !require;
        out_dim = static_cast<int>(w->dim(0));
        in_dim = static_cast<int>(w->dim(1));
        weight = w->data;
        if (const TensorF32* bi = b.find(prefix + ".bias"); bi && !bi->empty()) {
            bias = bi->data;
        } else {
            bias.clear();
        }
        return true;
    }

    void forward(CpuPool& pool, const float* x, int T, float* y) const {
        linear_f32(pool, x, T, in_dim, weight.data(), bias.empty() ? nullptr : bias.data(), out_dim, y);
    }
};

struct LayerNormW {
    int dim = 0;
    float eps = 1e-5f;
    std::vector<float> weight;
    std::vector<float> bias;

    bool load(const SafetensorsBundle& b, const std::string& prefix, float e) {
        const TensorF32* w = b.find(prefix + ".weight");
        if (!w || w->ndim() != 1) return false;
        dim = static_cast<int>(w->dim(0));
        eps = e;
        weight = w->data;
        if (const TensorF32* bi = b.find(prefix + ".bias"); bi && !bi->empty()) {
            bias = bi->data;
        } else {
            bias.clear();
        }
        return true;
    }

    void forward(const float* x, int T, float* y) const {
        layer_norm_f32(x, T, dim, weight.data(), bias.empty() ? nullptr : bias.data(), eps, y);
    }
};

struct TransformerLayerW {
    LayerNormW norm1;
    LayerNormW norm2;
    LinearW in_proj;
    LinearW out_proj;
    LinearW linear1;
    LinearW linear2;
    std::vector<float> scale1; // optional Mimi LayerScale [D]
    std::vector<float> scale2; // optional Mimi LayerScale [D]
};

struct KVCacheLayer {
    // Stored head-major: k[h][pos * hd + d] for blazing contiguous dot products in SDPA!
    int num_heads = 0;
    int head_dim = 0;
    int window = 0;       // 0 = full causal (FlowLM), >0 = sliding window (Mimi = 250)
    int base_pos = 0;     // absolute position of slot 0
    int seq_len = 0;      // number of stored frames in k/v
    std::vector<std::vector<float>> k;
    std::vector<std::vector<float>> v;

    void init(int H, int hd, int win = 0) {
        num_heads = H;
        head_dim = hd;
        window = win;
        base_pos = 0;
        seq_len = 0;
        k.assign(static_cast<size_t>(H), {});
        v.assign(static_cast<size_t>(H), {});
    }

    void append_and_trim(int L) {
        seq_len += L;
        if (window > 0 && seq_len > window * 2) {
            int drop = seq_len - window;
            const size_t drop_f = static_cast<size_t>(drop) * static_cast<size_t>(head_dim);
            for (int h = 0; h < num_heads; ++h) {
                auto& kh = k[static_cast<size_t>(h)];
                auto& vh = v[static_cast<size_t>(h)];
                kh.erase(kh.begin(), kh.begin() + static_cast<std::ptrdiff_t>(drop_f));
                vh.erase(vh.begin(), vh.begin() + static_cast<std::ptrdiff_t>(drop_f));
            }
            base_pos += drop;
            seq_len -= drop;
        }
    }
};

struct TransformerW {
    int d_model = 512;
    int num_heads = 8;
    int head_dim = 64;
    float max_period = 10000.0f;
    std::vector<float> inv_freq;
    std::vector<TransformerLayerW> layers;

    bool load(const SafetensorsBundle& b, const std::string& prefix, int n_layers, int n_heads, float period, std::string& err) {
        num_heads = n_heads;
        max_period = period;
        layers.clear();
        layers.resize(static_cast<size_t>(n_layers));
        for (int i = 0; i < n_layers; ++i) {
            std::string p = prefix + ".layers." + std::to_string(i) + ".";
            auto& l = layers[static_cast<size_t>(i)];
            if (!l.norm1.load(b, p + "norm1", 1e-5f) ||
                !l.norm2.load(b, p + "norm2", 1e-5f) ||
                !l.in_proj.load(b, p + "self_attn.in_proj") ||
                !l.out_proj.load(b, p + "self_attn.out_proj") ||
                !l.linear1.load(b, p + "linear1") ||
                !l.linear2.load(b, p + "linear2")) {
                err = "Missing Phonon transformer weights at " + p;
                return false;
            }
            if (const TensorF32* s1 = b.find(p + "layer_scale_1.scale")) l.scale1 = s1->data;
            else if (const TensorF32* s1u = b.find(p + "layer_scale_1_scale")) l.scale1 = s1u->data;
            if (const TensorF32* s2 = b.find(p + "layer_scale_2.scale")) l.scale2 = s2->data;
            else if (const TensorF32* s2u = b.find(p + "layer_scale_2_scale")) l.scale2 = s2u->data;
        }
        d_model = layers[0].norm1.dim;
        head_dim = d_model / num_heads;
        inv_freq.resize(static_cast<size_t>(head_dim / 2));
        for (int i = 0; i < head_dim / 2; ++i) {
            inv_freq[static_cast<size_t>(i)] =
                static_cast<float>(std::pow(static_cast<double>(max_period), -2.0 * static_cast<double>(i) / static_cast<double>(head_dim)));
        }
        return true;
    }

    // Runs x [L, D] in-place at absolute position offset using per-layer KV caches.
    void forward(CpuPool& pool, std::vector<float>& x, int L, int offset, std::vector<KVCacheLayer>& caches) const {
        const int D = d_model;
        const int H = num_heads;
        const int hd = head_dim;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        std::vector<float> norm_buf(static_cast<size_t>(L) * D);
        std::vector<float> qkv(static_cast<size_t>(L) * 3 * D);
        std::vector<float> attn_out(static_cast<size_t>(L) * D);
        std::vector<float> proj_out(static_cast<size_t>(L) * D);
        std::vector<float> q_rot(static_cast<size_t>(L) * D);
        const int ffn_dim = layers[0].linear1.out_dim;
        std::vector<float> mlp_mid(static_cast<size_t>(L) * ffn_dim);

        for (size_t li = 0; li < layers.size(); ++li) {
            const auto& l = layers[li];
            auto& cache = caches[li];

            l.norm1.forward(x.data(), L, norm_buf.data());
            l.in_proj.forward(pool, norm_buf.data(), L, qkv.data());

            // Reserve & write rotated K, raw V into KV cache, and rotated Q into q_rot
            const int old_len = cache.seq_len;
            for (int h = 0; h < H; ++h) {
                auto& kh = cache.k[static_cast<size_t>(h)];
                auto& vh = cache.v[static_cast<size_t>(h)];
                kh.resize(static_cast<size_t>(old_len + L) * hd);
                vh.resize(static_cast<size_t>(old_len + L) * hd);
                for (int t = 0; t < L; ++t) {
                    const float* row = qkv.data() + static_cast<size_t>(t) * 3 * D;
                    float* qdst = q_rot.data() + static_cast<size_t>(t) * D + static_cast<size_t>(h) * hd;
                    float* kdst = kh.data() + static_cast<size_t>(old_len + t) * hd;
                    float* vdst = vh.data() + static_cast<size_t>(old_len + t) * hd;
                    std::memcpy(qdst, row + 0 * D + h * hd, static_cast<size_t>(hd) * sizeof(float));
                    std::memcpy(kdst, row + 1 * D + h * hd, static_cast<size_t>(hd) * sizeof(float));
                    std::memcpy(vdst, row + 2 * D + h * hd, static_cast<size_t>(hd) * sizeof(float));
                    apply_rope_interleaved(qdst, hd, offset + t, inv_freq);
                    apply_rope_interleaved(kdst, hd, offset + t, inv_freq);
                }
            }
            const int new_total = old_len + L;
            const int base_pos = cache.base_pos;
            const int win = cache.window;

            // Multi-head causal (or sliding-window) SDPA parallelized across heads
            pool.parallel_for(H, 1, [&](int h0, int h1) {
                std::vector<float> scores(static_cast<size_t>(new_total));
                for (int h = h0; h < h1; ++h) {
                    const float* kh = cache.k[static_cast<size_t>(h)].data();
                    const float* vh = cache.v[static_cast<size_t>(h)].data();
                    for (int t = 0; t < L; ++t) {
                        const int q_pos = offset + t;
                        const int k_max_slot = std::min(new_total - 1, q_pos - base_pos);
                        int k_min_slot = 0;
                        if (win > 0) {
                            const int min_abs = q_pos - win + 1;
                            if (min_abs > base_pos) k_min_slot = min_abs - base_pos;
                        }
                        const float* qt = q_rot.data() + static_cast<size_t>(t) * D + static_cast<size_t>(h) * hd;
                        float max_s = -1e30f;
                        for (int s = k_min_slot; s <= k_max_slot; ++s) {
                            float sc = dot_f32(qt, kh + static_cast<size_t>(s) * hd, hd) * scale;
                            scores[static_cast<size_t>(s)] = sc;
                            if (sc > max_s) max_s = sc;
                        }
                        float sum_exp = 0.0f;
                        for (int s = k_min_slot; s <= k_max_slot; ++s) {
                            float e = std::exp(scores[static_cast<size_t>(s)] - max_s);
                            scores[static_cast<size_t>(s)] = e;
                            sum_exp += e;
                        }
                        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
                        float* dst = attn_out.data() + static_cast<size_t>(t) * D + static_cast<size_t>(h) * hd;
                        std::memset(dst, 0, static_cast<size_t>(hd) * sizeof(float));
                        for (int s = k_min_slot; s <= k_max_slot; ++s) {
                            axpy_f32(dst, vh + static_cast<size_t>(s) * hd, scores[static_cast<size_t>(s)] * inv_sum, hd);
                        }
                    }
                }
            });

            cache.append_and_trim(L);

            l.out_proj.forward(pool, attn_out.data(), L, proj_out.data());
            if (!l.scale1.empty()) {
                for (int t = 0; t < L; ++t) {
                    float* xt = x.data() + static_cast<size_t>(t) * D;
                    const float* pt = proj_out.data() + static_cast<size_t>(t) * D;
                    for (int i = 0; i < D; ++i) xt[i] += pt[i] * l.scale1[static_cast<size_t>(i)];
                }
            } else {
                for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
            }

            // FFN block
            l.norm2.forward(x.data(), L, norm_buf.data());
            l.linear1.forward(pool, norm_buf.data(), L, mlp_mid.data());
            for (float& v : mlp_mid) v = gelu_erf(v);
            l.linear2.forward(pool, mlp_mid.data(), L, proj_out.data());
            if (!l.scale2.empty()) {
                for (int t = 0; t < L; ++t) {
                    float* xt = x.data() + static_cast<size_t>(t) * D;
                    const float* pt = proj_out.data() + static_cast<size_t>(t) * D;
                    for (int i = 0; i < D; ++i) xt[i] += pt[i] * l.scale2[static_cast<size_t>(i)];
                }
            } else {
                for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
            }
        }
    }
};

struct FlowBlockW {
    LayerNormW in_ln;
    LinearW mlp0;
    LinearW mlp2;
    LinearW ada_mod; // [3*D, D]
};

struct FlowHeadW {
    LinearW cond_embed;
    LinearW input_proj;
    std::vector<FlowBlockW> blocks;
    LinearW final_ada;    // [2*D, D]
    LinearW final_linear; // [latent, D]
    std::vector<float> time_vec; // precomputed 0.5 * (time_embed(0, 0) + time_embed(1, 1))

    bool eval_time_embed(CpuPool& pool, const SafetensorsBundle& b, const std::string& prefix, float t, std::vector<float>& out) const {
        const TensorF32* freqs = b.find(prefix + ".freqs");
        const TensorF32* alpha = b.find(prefix + ".mlp.3.alpha");
        LinearW l0, l2;
        if (!freqs || !alpha || !l0.load(b, prefix + ".mlp.0") || !l2.load(b, prefix + ".mlp.2")) return false;
        const int nf = static_cast<int>(freqs->numel());
        std::vector<float> cs(static_cast<size_t>(2 * nf));
        for (int i = 0; i < nf; ++i) {
            float a = freqs->data[static_cast<size_t>(i)] * t;
            cs[static_cast<size_t>(i)] = std::cos(a);
            cs[static_cast<size_t>(nf + i)] = std::sin(a);
        }
        std::vector<float> h(static_cast<size_t>(l0.out_dim));
        l0.forward(pool, cs.data(), 1, h.data());
        for (float& v : h) v = silu(v);
        std::vector<float> y(static_cast<size_t>(l2.out_dim));
        l2.forward(pool, h.data(), 1, y.data());
        out.resize(static_cast<size_t>(l2.out_dim));
        rms_norm_f32(y.data(), l2.out_dim, alpha->data.data(), 1e-5f, out.data());
        return true;
    }

    bool load(CpuPool& pool, const SafetensorsBundle& b, const std::string& prefix, int depth, std::string& err) {
        if (!cond_embed.load(b, prefix + ".cond_embed") ||
            !input_proj.load(b, prefix + ".input_proj") ||
            !final_ada.load(b, prefix + ".final_layer.adaLN_modulation.1") ||
            !final_linear.load(b, prefix + ".final_layer.linear")) {
            err = "Missing Phonon FlowHead weights under " + prefix;
            return false;
        }
        blocks.resize(static_cast<size_t>(depth));
        for (int i = 0; i < depth; ++i) {
            std::string p = prefix + ".res_blocks." + std::to_string(i) + ".";
            auto& blk = blocks[static_cast<size_t>(i)];
            if (!blk.in_ln.load(b, p + "in_ln", 1e-6f) ||
                !blk.mlp0.load(b, p + "mlp.0") ||
                !blk.mlp2.load(b, p + "mlp.2") ||
                !blk.ada_mod.load(b, p + "adaLN_modulation.1")) {
                err = "Missing Phonon FlowBlock weights at " + p;
                return false;
            }
        }
        std::vector<float> t0, t1;
        if (!eval_time_embed(pool, b, prefix + ".time_embed.0", 0.0f, t0) ||
            !eval_time_embed(pool, b, prefix + ".time_embed.1", 1.0f, t1)) {
            err = "Missing Phonon FlowHead time_embed weights";
            return false;
        }
        time_vec.resize(t0.size());
        for (size_t i = 0; i < t0.size(); ++i) time_vec[i] = 0.5f * (t0[i] + t1[i]);
        return true;
    }

    void sample(CpuPool& pool, const float* cond_h, const float* noise, float* out_latent) const {
        const int D = cond_embed.out_dim;
        const int Ldim = final_linear.out_dim;

        std::vector<float> y(static_cast<size_t>(D));
        cond_embed.forward(pool, cond_h, 1, y.data());
        for (int i = 0; i < D; ++i) y[static_cast<size_t>(i)] = silu(y[static_cast<size_t>(i)] + time_vec[static_cast<size_t>(i)]);

        std::vector<float> x(static_cast<size_t>(D));
        input_proj.forward(pool, noise, 1, x.data());

        std::vector<float> mod(static_cast<size_t>(3 * D));
        std::vector<float> xn(static_cast<size_t>(D));
        std::vector<float> hm(static_cast<size_t>(D));
        std::vector<float> h2(static_cast<size_t>(D));

        for (const auto& blk : blocks) {
            blk.ada_mod.forward(pool, y.data(), 1, mod.data());
            const float* shift = mod.data();
            const float* scale = mod.data() + D;
            const float* gate = mod.data() + 2 * D;
            blk.in_ln.forward(x.data(), 1, xn.data());
            for (int i = 0; i < D; ++i) xn[static_cast<size_t>(i)] = xn[static_cast<size_t>(i)] * (1.0f + scale[i]) + shift[i];
            blk.mlp0.forward(pool, xn.data(), 1, hm.data());
            for (float& v : hm) v = silu(v);
            blk.mlp2.forward(pool, hm.data(), 1, h2.data());
            for (int i = 0; i < D; ++i) x[static_cast<size_t>(i)] += gate[i] * h2[static_cast<size_t>(i)];
        }

        std::vector<float> fmod(static_cast<size_t>(2 * D));
        final_ada.forward(pool, y.data(), 1, fmod.data());
        layer_norm_f32(x.data(), 1, D, nullptr, nullptr, 1e-6f, xn.data());
        for (int i = 0; i < D; ++i) xn[static_cast<size_t>(i)] = xn[static_cast<size_t>(i)] * (1.0f + fmod[D + i]) + fmod[i];
        final_linear.forward(pool, xn.data(), 1, out_latent);
        for (int i = 0; i < Ldim; ++i) out_latent[i] += noise[i];
    }
};

// Causal stride-1 dilated Conv1d stored in GEMM-ready [Cout, K * Cin] layout
struct Conv1dW {
    int out_ch = 0;
    int in_ch = 0;
    int kernel = 0;
    int dilation = 1;
    std::vector<float> weight_gemm; // [Cout, K * Cin]
    std::vector<float> bias;        // [Cout]

    bool load(const SafetensorsBundle& b, const std::string& prefix, int dil) {
        const TensorF32* w = b.find(prefix + ".weight");
        if (!w || w->ndim() != 3) return false;
        out_ch = static_cast<int>(w->dim(0));
        in_ch = static_cast<int>(w->dim(1));
        kernel = static_cast<int>(w->dim(2));
        dilation = dil;
        // Raw PyTorch layout is [Cout, Cin, K]; reorder to [Cout, K, Cin] so each tap is contiguous in Cin!
        weight_gemm.resize(static_cast<size_t>(out_ch) * kernel * in_ch);
        for (int oc = 0; oc < out_ch; ++oc) {
            for (int ic = 0; ic < in_ch; ++ic) {
                for (int k = 0; k < kernel; ++k) {
                    float val = w->data[(static_cast<size_t>(oc) * in_ch + ic) * kernel + k];
                    weight_gemm[(static_cast<size_t>(oc) * kernel + k) * in_ch + ic] = val;
                }
            }
        }
        if (const TensorF32* bi = b.find(prefix + ".bias"); bi && !bi->empty()) {
            bias = bi->data;
        } else {
            bias.clear();
        }
        return true;
    }

    // Stateful streaming causal Conv1d: x [T, Cin] -> y [T, Cout]
    void forward(CpuPool& pool, const float* x, int T, std::vector<float>& hist, std::vector<float>& y) const {
        const int pad = (kernel - 1) * dilation;
        y.resize(static_cast<size_t>(T) * out_ch);
        const float* bi = bias.empty() ? nullptr : bias.data();

        if (kernel == 1) {
            linear_f32(pool, x, T, in_ch, weight_gemm.data(), bi, out_ch, y.data());
            return;
        }

        if (static_cast<int>(hist.size()) != pad * in_ch) {
            hist.assign(static_cast<size_t>(pad) * in_ch, 0.0f);
        }

        // Build contiguous padded buffer [pad + T, Cin]
        std::vector<float> buf(static_cast<size_t>(pad + T) * in_ch);
        if (pad > 0) std::memcpy(buf.data(), hist.data(), static_cast<size_t>(pad) * in_ch * sizeof(float));
        std::memcpy(buf.data() + static_cast<size_t>(pad) * in_ch, x, static_cast<size_t>(T) * in_ch * sizeof(float));

        // Update history with last `pad` timesteps
        if (pad > 0) {
            std::memcpy(hist.data(), buf.data() + static_cast<size_t>(T) * in_ch, static_cast<size_t>(pad) * in_ch * sizeof(float));
        }

        // Tiled im2col + AVX2 GEMM in cache-friendly blocks of 256 timesteps
        const int col_dim = kernel * in_ch;
        constexpr int kBlock = 256;
        std::vector<float> col_buf(static_cast<size_t>(std::min(T, kBlock)) * col_dim);

        for (int t0 = 0; t0 < T; t0 += kBlock) {
            int blk = std::min(kBlock, T - t0);
            for (int dt = 0; dt < blk; ++dt) {
                float* dst = col_buf.data() + static_cast<size_t>(dt) * col_dim;
                for (int k = 0; k < kernel; ++k) {
                    const float* src = buf.data() + static_cast<size_t>(t0 + dt + k * dilation) * in_ch;
                    std::memcpy(dst + static_cast<size_t>(k) * in_ch, src, static_cast<size_t>(in_ch) * sizeof(float));
                }
            }
            linear_f32(pool, col_buf.data(), blk, col_dim, weight_gemm.data(), bi, out_ch,
                       y.data() + static_cast<size_t>(t0) * out_ch);
        }
    }
};

// Causal overlap-add ConvTranspose1d (kernel == 2 * stride)
struct ConvTr1dW {
    int in_ch = 0;
    int out_ch = 0;
    int stride = 0;
    bool depthwise = false;
    std::vector<float> weight_gemm; // Full: [2*S * Cout, Cin]; Depthwise: [2*S, C]
    std::vector<float> bias;        // [Cout] or empty

    bool load_full(const SafetensorsBundle& b, const std::string& prefix) {
        const TensorF32* w = b.find(prefix + ".weight");
        if (!w || w->ndim() != 3) return false;
        in_ch = static_cast<int>(w->dim(0));
        out_ch = static_cast<int>(w->dim(1));
        int k = static_cast<int>(w->dim(2));
        stride = k / 2;
        depthwise = false;
        // Raw shape [Cin, Cout, K]. For output row r = k*Cout + oc, weight is W[ic, oc, k].
        weight_gemm.resize(static_cast<size_t>(k) * out_ch * in_ch);
        for (int ic = 0; ic < in_ch; ++ic) {
            for (int oc = 0; oc < out_ch; ++oc) {
                for (int ki = 0; ki < k; ++ki) {
                    float val = w->data[(static_cast<size_t>(ic) * out_ch + oc) * k + ki];
                    weight_gemm[(static_cast<size_t>(ki) * out_ch + oc) * in_ch + ic] = val;
                }
            }
        }
        if (const TensorF32* bi = b.find(prefix + ".bias"); bi && !bi->empty()) {
            bias = bi->data;
        } else {
            bias.clear();
        }
        return true;
    }

    bool load_depthwise(const SafetensorsBundle& b, const std::string& tensor_name) {
        const TensorF32* w = b.find(tensor_name);
        if (!w || w->ndim() != 3) return false;
        in_ch = static_cast<int>(w->dim(0));
        out_ch = in_ch;
        int k = static_cast<int>(w->dim(2));
        stride = k / 2;
        depthwise = true;
        // Raw shape [C, 1, K] -> reorder to [K, C]
        weight_gemm.resize(static_cast<size_t>(k) * in_ch);
        for (int c = 0; c < in_ch; ++c) {
            for (int ki = 0; ki < k; ++ki) {
                weight_gemm[static_cast<size_t>(ki) * in_ch + c] = w->data[static_cast<size_t>(c) * k + ki];
            }
        }
        bias.clear();
        return true;
    }

    // Stateful streaming overlap-add: x [T, Cin] -> y [T*S, Cout], prev_tail [S, Cout]
    void forward(CpuPool& pool, const float* x, int T, std::vector<float>& prev_tail, std::vector<float>& y) const {
        const int S = stride;
        const int C = out_ch;
        const int k = 2 * S;
        if (static_cast<int>(prev_tail.size()) != S * C) {
            prev_tail.assign(static_cast<size_t>(S) * C, 0.0f);
        }
        y.resize(static_cast<size_t>(T) * S * C);

        if (depthwise) {
            for (int t = 0; t < T; ++t) {
                const float* xt = x + static_cast<size_t>(t) * C;
                float* yt = y.data() + static_cast<size_t>(t) * S * C;
                for (int s = 0; s < S; ++s) {
                    const float* w_head = weight_gemm.data() + static_cast<size_t>(s) * C;
                    const float* pt = prev_tail.data() + static_cast<size_t>(s) * C;
                    float* dst = yt + static_cast<size_t>(s) * C;
                    for (int c = 0; c < C; ++c) dst[c] = xt[c] * w_head[c] + pt[c];
                }
                for (int s = 0; s < S; ++s) {
                    const float* w_tail = weight_gemm.data() + static_cast<size_t>(S + s) * C;
                    float* pt = prev_tail.data() + static_cast<size_t>(s) * C;
                    for (int c = 0; c < C; ++c) pt[c] = xt[c] * w_tail[c];
                }
            }
            return;
        }

        // Full ConvTr via tiled AVX2 GEMM: z [blk, 2*S*C] = x [blk, Cin] @ W[2*S*C, Cin]^T
        constexpr int kBlock = 128;
        std::vector<float> z(static_cast<size_t>(std::min(T, kBlock)) * k * C);
        const int SC = S * C;
        for (int t0 = 0; t0 < T; t0 += kBlock) {
            int blk = std::min(kBlock, T - t0);
            linear_f32(pool, x + static_cast<size_t>(t0) * in_ch, blk, in_ch, weight_gemm.data(), nullptr, k * C, z.data());
            for (int dt = 0; dt < blk; ++dt) {
                const float* head = z.data() + static_cast<size_t>(dt) * k * C;
                const float* tail = head + SC;
                float* dst = y.data() + static_cast<size_t>(t0 + dt) * SC;
                if (!bias.empty()) {
                    for (int s = 0; s < S; ++s) {
                        for (int c = 0; c < C; ++c) {
                            int idx = s * C + c;
                            dst[idx] = head[idx] + prev_tail[static_cast<size_t>(idx)] + bias[static_cast<size_t>(c)];
                        }
                    }
                } else {
                    for (int idx = 0; idx < SC; ++idx) {
                        dst[idx] = head[idx] + prev_tail[static_cast<size_t>(idx)];
                    }
                }
                std::memcpy(prev_tail.data(), tail, static_cast<size_t>(SC) * sizeof(float));
            }
        }
    }
};

struct SeanetLayerW {
    enum class Kind { Elu, Conv, ConvTr, Res };
    Kind kind = Kind::Elu;
    Conv1dW conv;
    ConvTr1dW convtr;
    Conv1dW res0;
    Conv1dW res1;
};

struct MimiDecoderW {
    LinearW output_proj; // [512, 32]
    ConvTr1dW upsample;  // depthwise [512, 1, 32], stride=16
    TransformerW transformer;
    int context = 250;
    std::vector<SeanetLayerW> layers;

    struct State {
        std::vector<float> upsample_tail;
        std::vector<KVCacheLayer> kv;
        int pos = 0;
        std::vector<std::vector<float>> conv_hist_a;
        std::vector<std::vector<float>> conv_hist_b;
        std::vector<std::vector<float>> convtr_tail;
    };

    State new_state() const {
        State st;
        st.kv.resize(transformer.layers.size());
        for (auto& c : st.kv) c.init(transformer.num_heads, transformer.head_dim, context);
        st.conv_hist_a.resize(layers.size());
        st.conv_hist_b.resize(layers.size());
        st.convtr_tail.resize(layers.size());
        return st;
    }

    bool load(const SafetensorsBundle& b, const PhononConfig& cfg, std::string& err) {
        context = cfg.mimi_context;
        const TensorF32* op = b.find("mimi.quantizer.output_proj.weight");
        if (!op || op->ndim() != 3 || op->dim(2) != 1) {
            err = "Missing or invalid mimi.quantizer.output_proj.weight";
            return false;
        }
        output_proj.out_dim = static_cast<int>(op->dim(0));
        output_proj.in_dim = static_cast<int>(op->dim(1));
        output_proj.weight = op->data;
        output_proj.bias.clear();

        if (!upsample.load_depthwise(b, "mimi.upsample.convtr.convtr.weight")) {
            err = "Missing mimi.upsample.convtr.convtr.weight";
            return false;
        }
        if (!transformer.load(b, "mimi.decoder_transformer.transformer", cfg.mimi_num_layers,
                              cfg.mimi_num_heads, cfg.mimi_max_period, err)) {
            return false;
        }

        const std::string prefix = "mimi.decoder.model.";
        int last = -1;
        for (const auto& [name, _] : b.tensors) {
            if (name.rfind(prefix, 0) == 0) {
                size_t dot = name.find('.', prefix.size());
                if (dot != std::string::npos) {
                    int idx = std::atoi(name.substr(prefix.size(), dot - prefix.size()).c_str());
                    if (idx > last) last = idx;
                }
            }
        }
        if (last < 0) {
            err = "Missing mimi.decoder.model.* weights";
            return false;
        }

        layers.clear();
        layers.resize(static_cast<size_t>(last + 1));
        int dilation = 1;
        for (int i = 0; i <= last; ++i) {
            std::string p = prefix + std::to_string(i);
            auto& l = layers[static_cast<size_t>(i)];
            if (b.find(p + ".conv.weight")) {
                l.kind = SeanetLayerW::Kind::Conv;
                if (!l.conv.load(b, p + ".conv", 1)) { err = "Bad conv at " + p; return false; }
            } else if (b.find(p + ".convtr.weight")) {
                l.kind = SeanetLayerW::Kind::ConvTr;
                if (!l.convtr.load_full(b, p + ".convtr")) { err = "Bad convtr at " + p; return false; }
                dilation = 1;
            } else if (b.find(p + ".block.1.conv.weight")) {
                l.kind = SeanetLayerW::Kind::Res;
                if (!l.res0.load(b, p + ".block.1.conv", dilation) ||
                    !l.res1.load(b, p + ".block.3.conv", 1)) {
                    err = "Bad residual block at " + p;
                    return false;
                }
                dilation *= cfg.mimi_dilation_base;
            } else {
                l.kind = SeanetLayerW::Kind::Elu;
            }
        }
        return true;
    }

    // Decodes normalized latents [T, 32] into 24 kHz PCM [T * 1920]
    std::vector<float> decode(CpuPool& pool, State& st, const float* latents, int T) const {
        std::vector<float> x(static_cast<size_t>(T) * output_proj.out_dim);
        output_proj.forward(pool, latents, T, x.data());

        std::vector<float> up;
        upsample.forward(pool, x.data(), T, st.upsample_tail, up);
        int cur_T = T * upsample.stride;

        transformer.forward(pool, up, cur_T, st.pos, st.kv);
        st.pos += cur_T;
        x = std::move(up);

        std::vector<float> tmp, tmp2;
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& l = layers[i];
            switch (l.kind) {
                case SeanetLayerW::Kind::Elu:
                    for (float& v : x) v = elu_fn(v);
                    break;
                case SeanetLayerW::Kind::Conv:
                    l.conv.forward(pool, x.data(), cur_T, st.conv_hist_a[i], tmp);
                    x.swap(tmp);
                    break;
                case SeanetLayerW::Kind::ConvTr:
                    l.convtr.forward(pool, x.data(), cur_T, st.convtr_tail[i], tmp);
                    cur_T *= l.convtr.stride;
                    x.swap(tmp);
                    break;
                case SeanetLayerW::Kind::Res: {
                    tmp.resize(x.size());
                    for (size_t k = 0; k < x.size(); ++k) tmp[k] = elu_fn(x[k]);
                    l.res0.forward(pool, tmp.data(), cur_T, st.conv_hist_a[i], tmp2);
                    for (float& v : tmp2) v = elu_fn(v);
                    l.res1.forward(pool, tmp2.data(), cur_T, st.conv_hist_b[i], tmp);
                    for (size_t k = 0; k < x.size(); ++k) x[k] += tmp[k];
                    break;
                }
            }
        }
        return x; // 1-channel 24 kHz waveform
    }
};

struct PhononVoiceEntry {
    std::string display_name;
    std::string source_note;
    std::filesystem::path external_path; // non-empty if loaded lazily from disk
    TensorF32 raw_speaker_wavs;          // [1, 512, N] when embedded or loaded
    bool prefilled = false;
    std::vector<KVCacheLayer> kv_cache;  // prefilled FlowLM KV cache
};

struct PhononEngine::Impl {
    std::unique_ptr<CpuPool> pool;
    PhononUnigramTokenizer tok;

    // FlowLM weights
    std::vector<float> embed_weight; // [vocab, 512]
    int vocab_size = 0;
    LinearW input_linear;            // [512, 32]
    LinearW speaker_proj;            // [512, 512]
    std::vector<float> bos_emb;      // [32]
    std::vector<float> emb_mean;     // [32]
    std::vector<float> emb_std;      // [32]
    std::vector<float> conditions;   // [512]
    TransformerW flow_lm;
    LayerNormW out_norm;
    LinearW out_eos;
    FlowHeadW flow_head;
    MimiDecoderW mimi;

    mutable std::mutex voice_mtx;
    std::map<std::string, PhononVoiceEntry> voices; // keyed by display_name
    std::unordered_map<std::string, std::string> folded_index; // folded -> display_name

    std::mutex infer_mtx;

    bool ensure_voice_prefilled(PhononVoiceEntry& ve, std::string& err) {
        if (ve.prefilled) return true;
        if (ve.raw_speaker_wavs.empty()) {
            if (ve.external_path.empty()) {
                err = "Voice '" + ve.display_name + "' has no speaker latent data.";
                return false;
            }
            SafetensorsBundle vb;
            if (!vb.load_safetensors_file(ve.external_path, err)) return false;
            const TensorF32* t = vb.find("speaker_wavs");
            if (!t && !vb.tensors.empty()) t = &vb.tensors.begin()->second;
            if (!t || t->ndim() != 3 || t->dim(0) != 1 || t->dim(1) != speaker_proj.in_dim || t->dim(2) <= 0) {
                err = "Invalid Phonon speaker latent shape in " + ve.external_path.string();
                return false;
            }
            ve.raw_speaker_wavs = *t;
        }

        const int C = static_cast<int>(ve.raw_speaker_wavs.dim(1)); // 512
        const int N = static_cast<int>(ve.raw_speaker_wavs.dim(2)); // 125
        // Transpose [1, C, N] -> [N, C]
        std::vector<float> transposed(static_cast<size_t>(N) * C);
        for (int c = 0; c < C; ++c) {
            for (int n = 0; n < N; ++n) {
                transposed[static_cast<size_t>(n) * C + c] = ve.raw_speaker_wavs.data[static_cast<size_t>(c) * N + n];
            }
        }
        std::vector<float> prompt(static_cast<size_t>(N) * speaker_proj.out_dim);
        speaker_proj.forward(*pool, transposed.data(), N, prompt.data());

        ve.kv_cache.resize(flow_lm.layers.size());
        for (auto& c : ve.kv_cache) c.init(flow_lm.num_heads, flow_lm.head_dim, 0);
        flow_lm.forward(*pool, prompt, N, 0, ve.kv_cache);
        ve.prefilled = true;
        return true;
    }

    void register_voice(const std::string& name, PhononVoiceEntry&& entry, bool overwrite = false) {
        std::string folded = fold_voice_name(name);
        if (!overwrite && folded_index.count(folded)) return;
        if (overwrite && folded_index.count(folded)) {
            voices.erase(folded_index[folded]);
        }
        entry.display_name = name;
        folded_index[folded] = name;
        voices[name] = std::move(entry);
    }
};

PhononEngine::PhononEngine() : impl_(std::make_unique<Impl>()) {}
PhononEngine::~PhononEngine() = default;

std::filesystem::path PhononEngine::discover_model_source(const std::filesystem::path& override_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto is_valid_source = [&](const fs::path& p) -> bool {
        if (p.empty() || !fs::exists(p, ec)) return false;
        if (fs::is_regular_file(p, ec)) return true; // Ollama manifest
        if (fs::is_directory(p, ec)) {
            return fs::exists(p / "config.json", ec) && fs::exists(p / "tokenizer.json", ec);
        }
        return false;
    };

    if (is_valid_source(override_path)) return override_path;

    std::vector<fs::path> candidates;
    std::string env_dir = get_env_str("HAVEN_VOICE_PHONON_DIR");
    if (!env_dir.empty()) candidates.emplace_back(env_dir);

#ifdef _WIN32
    std::string home = get_env_str("USERPROFILE");
#else
    std::string home = get_env_str("HOME");
#endif
    if (!home.empty()) {
        fs::path hp(home);
        candidates.push_back(hp / "HavenSuite" / "models" / "voices" / "phonon");
        candidates.push_back(hp / "HavenSuite" / "models" / "phonon");
        // Zero-copy Ollama Phonon manifests (prefer ash first since it bundles Harper/Zoey, then en)
        candidates.push_back(hp / ".ollama" / "models" / "manifests" / "registry.ollama.ai" / "library" / "phonon" / "ash");
        candidates.push_back(hp / ".ollama" / "models" / "manifests" / "registry.ollama.ai" / "library" / "phonon" / "en");
    }
    candidates.push_back(fs::current_path() / "models" / "phonon");
    candidates.push_back(fs::current_path() / "phonon");

    for (const auto& c : candidates) {
        if (is_valid_source(c)) return c;
    }
    return {};
}

std::vector<std::filesystem::path> PhononEngine::discover_voice_dirs(const std::filesystem::path& model_source) {
    namespace fs = std::filesystem;
    std::vector<fs::path> dirs;
    std::error_code ec;
    auto push_if_dir = [&](const fs::path& d) {
        if (!d.empty() && fs::is_directory(d, ec)) dirs.push_back(d);
    };

    std::string env_v = get_env_str("HAVEN_VOICE_PHONON_VOICES_DIR");
    if (!env_v.empty()) push_if_dir(env_v);
    if (!model_source.empty() && fs::is_directory(model_source, ec)) {
        push_if_dir(model_source / "voices");
    }
#ifdef _WIN32
    std::string home = get_env_str("USERPROFILE");
#else
    std::string home = get_env_str("HOME");
#endif
    if (!home.empty()) {
        fs::path hp(home);
        push_if_dir(hp / "HavenSuite" / "models" / "voices" / "phonon" / "voices");
        push_if_dir(hp / "HavenSuite" / "models" / "phonon" / "voices");
        push_if_dir(hp / "source" / "ag2-discord-gateway" / "data" / "voices");
    }
    return dirs;
}

bool PhononEngine::initialize(
    const std::filesystem::path& model_source,
    const std::vector<std::filesystem::path>& extra_voice_dirs,
    int threads,
    std::string& error) {
    namespace fs = std::filesystem;
    loaded_ = false;
    source_path_ = discover_model_source(model_source);
    if (source_path_.empty()) {
        error = "No Phonon model found (checked --phonon-dir, ~/HavenSuite/models/voices/phonon, and ~/.ollama/models/manifests/.../phonon).";
        return false;
    }

    impl_->pool = std::make_unique<CpuPool>(threads);

    SafetensorsBundle bundle;
    std::error_code ec;
    bool ok = false;
    if (fs::is_regular_file(source_path_, ec)) {
        ok = bundle.load_ollama_manifest(source_path_, error);
    } else if (fs::is_directory(source_path_, ec)) {
        ok = bundle.load_hf_directory(source_path_, error);
    } else {
        error = "Phonon source path is neither file nor directory: " + source_path_.string();
        return false;
    }
    if (!ok) return false;

    // Parse config.json
    auto cfg_it = bundle.json_files.find("config.json");
    if (cfg_it == bundle.json_files.end()) {
        error = "Phonon bundle missing config.json";
        return false;
    }
    JsonVal cfg_j;
    if (!parse_json(cfg_it->second, cfg_j, error)) return false;

    cfg_ = PhononConfig{};
    if (const JsonVal* fl = cfg_j.get("flow_lm"); fl && fl->is_object()) {
        cfg_.flow_d_model = static_cast<int>(fl->integer("d_model", 512));
        cfg_.flow_num_heads = static_cast<int>(fl->integer("num_heads", 8));
        cfg_.flow_num_layers = static_cast<int>(fl->integer("num_layers", 6));
        cfg_.flow_max_period = static_cast<float>(fl->num("max_period", 10000.0));
        cfg_.flow_depth = static_cast<int>(fl->integer("flow_depth", 6));
        cfg_.latent_dim = static_cast<int>(fl->integer("ldim", 32));
    }
    if (const JsonVal* mm = cfg_j.get("mimi"); mm && mm->is_object()) {
        cfg_.mimi_sample_rate = static_cast<int>(mm->integer("sample_rate", 24000));
        cfg_.mimi_frame_rate = mm->num("frame_rate", 12.5);
        cfg_.mimi_dilation_base = static_cast<int>(mm->integer("dilation_base", 2));
        cfg_.mimi_num_heads = static_cast<int>(mm->integer("transformer_num_heads", 8));
        cfg_.mimi_num_layers = static_cast<int>(mm->integer("transformer_num_layers", 2));
        cfg_.mimi_context = static_cast<int>(mm->integer("transformer_context", 250));
        cfg_.mimi_max_period = static_cast<float>(mm->num("transformer_max_period", 10000.0));
    }
    cfg_.temperature = static_cast<float>(cfg_j.num("temp", 0.3));
    cfg_.lsd_decode_steps = static_cast<int>(cfg_j.integer("lsd_decode_steps", 1));
    cfg_.eos_threshold = static_cast<float>(cfg_j.num("eos_threshold", 4.0));

    // generation_config.json temperature overrides config.json temp (matches upstream Gradium / Ollama)
    if (auto gen_it = bundle.json_files.find("generation_config.json"); gen_it != bundle.json_files.end()) {
        JsonVal gen_j;
        std::string gerr;
        if (parse_json(gen_it->second, gen_j, gerr)) {
            if (const JsonVal* tv = gen_j.get("temperature"); tv && tv->is_number()) {
                cfg_.temperature = static_cast<float>(tv->nval);
            }
            if (const JsonVal* ev = gen_j.get("eos_threshold"); ev && ev->is_number()) {
                cfg_.eos_threshold = static_cast<float>(ev->nval);
            }
        }
    }

    if (cfg_.flow_d_model != 512 || cfg_.lsd_decode_steps != 1 || cfg_.mimi_sample_rate != kSampleRate) {
        error = "Unsupported Phonon model configuration";
        return false;
    }

    // Parse tokenizer.json
    auto tok_it = bundle.json_files.find("tokenizer.json");
    if (tok_it == bundle.json_files.end()) {
        error = "Phonon bundle missing tokenizer.json";
        return false;
    }
    if (!impl_->tok.load_from_json_text(tok_it->second, error)) return false;

    // Load FlowLM + FlowHead + Mimi weights
    if (!impl_->flow_lm.load(bundle, "flow_lm.transformer", cfg_.flow_num_layers, cfg_.flow_num_heads, cfg_.flow_max_period, error))
        return false;
    if (!impl_->flow_head.load(*impl_->pool, bundle, "flow_lm.flow_net", cfg_.flow_depth, error))
        return false;
    if (!impl_->mimi.load(bundle, cfg_, error))
        return false;

    const TensorF32* emb = bundle.find("flow_lm.condition_provider.conditioners.transcript_in_segment.embed.weight");
    const TensorF32* bos = bundle.find("flow_lm.bos_emb");
    const TensorF32* mean = bundle.find("flow_lm.emb_mean");
    const TensorF32* stdev = bundle.find("flow_lm.emb_std");
    if (!emb || emb->ndim() != 2 || !bos || !mean || !stdev ||
        !impl_->input_linear.load(bundle, "flow_lm.input_linear") ||
        !impl_->speaker_proj.load(bundle, "flow_lm.condition_provider.conditioners.speaker_wavs.output_proj") ||
        !impl_->out_norm.load(bundle, "flow_lm.out_norm", 1e-5f) ||
        !impl_->out_eos.load(bundle, "flow_lm.out_eos")) {
        error = "Missing core FlowLM weights in Phonon bundle";
        return false;
    }
    impl_->vocab_size = static_cast<int>(emb->dim(0));
    impl_->embed_weight = emb->data;
    impl_->bos_emb = bos->data;
    impl_->emb_mean = mean->data;
    impl_->emb_std = stdev->data;

    // Precompute default Gradium conditioning vector: num_speakers=1 + duration_delta=0
    const TensorF32* num_emb = bundle.find("flow_lm.condition_provider.conditioners.num_speakers.embed.weight");
    LinearW num_proj, dur_proj;
    if (!num_emb || num_emb->ndim() != 2 || num_emb->dim(0) < 2 || num_emb->dim(1) != 16 ||
        !num_proj.load(bundle, "flow_lm.condition_provider.conditioners.num_speakers.output_proj") ||
        !dur_proj.load(bundle, "flow_lm.condition_provider.conditioners.duration_delta.output_proj")) {
        error = "Missing Gradium Phonon conditioner weights";
        return false;
    }
    std::vector<float> num_out(512), dur_out(512), dur_in(128, 0.0f);
    for (int i = 0; i < 64; ++i) dur_in[static_cast<size_t>(i)] = 1.0f; // cos(0)=1, sin(0)=0
    num_proj.forward(*impl_->pool, num_emb->data.data() + 16, 1, num_out.data());
    dur_proj.forward(*impl_->pool, dur_in.data(), 1, dur_out.data());
    impl_->conditions.resize(512);
    for (int i = 0; i < 512; ++i) {
        impl_->conditions[static_cast<size_t>(i)] = num_out[static_cast<size_t>(i)] + dur_out[static_cast<size_t>(i)];
    }

    // Register embedded voices (e.g. voices.default, voices.Harper, voices.ash, voices.Zoey)
    {
        std::lock_guard<std::mutex> lk(impl_->voice_mtx);
        impl_->voices.clear();
        impl_->folded_index.clear();
        for (const auto& [name, tensor] : bundle.tensors) {
            if (name.rfind("voices.", 0) != 0) continue;
            std::string vname = name.substr(7);
            if (vname.empty()) continue;
            if (tensor.ndim() == 3 && tensor.dim(0) == 1 && tensor.dim(1) == 512 && tensor.dim(2) > 0) {
                PhononVoiceEntry ve;
                ve.display_name = vname;
                ve.source_note = "Gradium Phonon embedded speaker (" + std::to_string(tensor.dim(2)) + " frames)";
                ve.raw_speaker_wavs = tensor;
                impl_->register_voice(vname, std::move(ve), true);
            }
        }
    }

    voice_dirs_ = discover_voice_dirs(source_path_);
    for (const auto& d : extra_voice_dirs) {
        if (!d.empty()) voice_dirs_.push_back(d);
    }
    scan_voice_directories(voice_dirs_);

    if (voice_count() == 0) {
        error = "Phonon loaded weights, but no speaker voice profiles (*.safetensors) were found.";
        return false;
    }

    loaded_ = true;
    return true;
}

size_t PhononEngine::scan_voice_directories(const std::vector<std::filesystem::path>& dirs) {
    namespace fs = std::filesystem;
    std::error_code ec;
    size_t added = 0;
    std::lock_guard<std::mutex> lk(impl_->voice_mtx);
    for (const auto& dir : dirs) {
        if (dir.empty() || !fs::is_directory(dir, ec)) continue;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string fname = entry.path().filename().string();
            if (!ends_with_ci(fname, ".safetensors")) continue;
            std::string stem = entry.path().stem().string();
            if (stem.empty()) continue;
            std::string folded = fold_voice_name(stem);
            if (impl_->folded_index.count(folded)) continue;
            PhononVoiceEntry ve;
            ve.display_name = stem;
            ve.source_note = "Gradium Phonon speaker profile (" + fname + ")";
            ve.external_path = entry.path();
            impl_->register_voice(stem, std::move(ve), false);
            added++;
        }
    }
    // Convenience alias: if Harper exists and ash does not yet exist, alias ash -> Harper
    if (impl_->folded_index.count("harper") && !impl_->folded_index.count("ash")) {
        const auto& hkey = impl_->folded_index["harper"];
        PhononVoiceEntry copy = impl_->voices[hkey];
        copy.display_name = "ash";
        copy.source_note = "Ash canonical voice (Phonon Harper)";
        impl_->register_voice("ash", std::move(copy), false);
        added++;
    }
    return added;
}

void PhononEngine::reload_voices() {
    if (!loaded_) return;
    scan_voice_directories(voice_dirs_);
}

std::string PhononEngine::resolve_voice_key(const std::string& voice_name) const {
    if (!loaded_) return {};
    std::string q = voice_name;
    if (q.rfind("phonon:", 0) == 0 || q.rfind("PHONON:", 0) == 0) q = q.substr(7);
    if (q.empty()) q = "default";
    std::lock_guard<std::mutex> lk(impl_->voice_mtx);
    if (impl_->voices.count(q)) return q;
    auto it = impl_->folded_index.find(fold_voice_name(q));
    if (it != impl_->folded_index.end()) return it->second;
    return {};
}

bool PhononEngine::has_voice(const std::string& voice_name) const {
    return !resolve_voice_key(voice_name).empty();
}

size_t PhononEngine::voice_count() const {
    std::lock_guard<std::mutex> lk(impl_->voice_mtx);
    return impl_->voices.size();
}

std::vector<VoiceDescriptor> PhononEngine::list_voices() const {
    std::vector<VoiceDescriptor> out;
    if (!loaded_) return out;
    std::lock_guard<std::mutex> lk(impl_->voice_mtx);
    out.reserve(impl_->voices.size());
    for (const auto& [name, ve] : impl_->voices) {
        VoiceDescriptor d;
        d.id = "phonon:" + name;
        d.name = name;
        d.engine = "phonon";
        d.recipe = name;
        d.notes = ve.source_note;
        out.push_back(std::move(d));
    }
    return out;
}

PhononSynthesisResult PhononEngine::synthesize(const PhononSynthesisRequest& req) {
    PhononSynthesisResult res;
    if (!loaded_) {
        res.error = "Phonon engine is not initialized.";
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();

    std::string vkey = resolve_voice_key(req.voice);
    if (vkey.empty()) {
        // Fallback to Harper or default when explicitly targeting Phonon
        vkey = resolve_voice_key("Harper");
        if (vkey.empty()) vkey = resolve_voice_key("default");
        if (vkey.empty()) {
            res.error = "Phonon voice '" + req.voice + "' not found.";
            return res;
        }
    }
    res.resolved_voice = vkey;

    std::string input_text = req.sanitize_rp_text ? sanitize_spoken_text(req.text) : req.text;
    std::string chunk_err;
    auto chunks = impl_->tok.split_chunks(input_text, chunk_err);
    if (chunks.empty()) {
        res.error = chunk_err.empty() ? "Input text is empty after sanitization." : chunk_err;
        return res;
    }

    // Serialize inference cleanly across concurrent HTTP requests while sharing prefilled voice caches
    std::lock_guard<std::mutex> infer_lk(impl_->infer_mtx);

    std::vector<KVCacheLayer> voice_kv;
    {
        std::lock_guard<std::mutex> vlk(impl_->voice_mtx);
        auto it = impl_->voices.find(vkey);
        if (it == impl_->voices.end()) {
            res.error = "Phonon voice '" + vkey + "' disappeared.";
            return res;
        }
        if (!impl_->ensure_voice_prefilled(it->second, res.error)) {
            return res;
        }
        voice_kv = it->second.kv_cache;
    }

    const float temp = (req.temperature >= 0.0f) ? req.temperature : cfg_.temperature;
    const float noise_std = std::sqrt(std::max(0.0f, temp));
    std::mt19937_64 rng;
    if (req.seed >= 0) {
        rng.seed(static_cast<uint64_t>(req.seed));
    } else {
        std::random_device rd;
        uint64_t s = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^
                     static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        rng.seed(s);
    }
    std::normal_distribution<float> norm_dist(0.0f, noise_std > 0.0f ? noise_std : 1.0f);

    const int D = cfg_.flow_d_model;
    const int Ldim = cfg_.latent_dim;
    constexpr int kMimiBatch = 8;

    std::vector<float> full_pcm;
    int total_frames = 0;

    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        std::string prep;
        int frames_after_eos = 1;
        if (!PhononUnigramTokenizer::prepare_text(chunks[ci], prep, frames_after_eos)) continue;

        auto tokens = impl_->tok.encode(prep);
        if (tokens.empty()) continue;

        const int max_frames = static_cast<int>(std::ceil((static_cast<double>(tokens.size()) / 3.0 + 2.0) * cfg_.mimi_frame_rate));

        // Start chunk from cached speaker prompt KV state
        std::vector<KVCacheLayer> caches = voice_kv;
        int offset = caches.empty() ? 0 : caches[0].seq_len;

        // Prefill text token embeddings
        const int n_tok = static_cast<int>(tokens.size());
        std::vector<float> tok_emb(static_cast<size_t>(n_tok) * D);
        for (int i = 0; i < n_tok; ++i) {
            int tid = std::clamp(static_cast<int>(tokens[static_cast<size_t>(i)]), 0, impl_->vocab_size - 1);
            std::memcpy(tok_emb.data() + static_cast<size_t>(i) * D,
                        impl_->embed_weight.data() + static_cast<size_t>(tid) * D,
                        static_cast<size_t>(D) * sizeof(float));
        }
        impl_->flow_lm.forward(*impl_->pool, tok_emb, n_tok, offset, caches);
        offset += n_tok;

        auto mimi_state = impl_->mimi.new_state();
        std::vector<float> prev = impl_->bos_emb;
        std::vector<float> step_in(static_cast<size_t>(D));
        std::vector<float> h_norm(static_cast<size_t>(D));
        std::vector<float> noise(static_cast<size_t>(Ldim));
        std::vector<float> latent_out(static_cast<size_t>(Ldim));
        std::vector<float> batch_latents;
        std::vector<float> chunk_pcm;

        int stop = max_frames;
        for (int generated = 0; generated < stop;) {
            int n = std::min(kMimiBatch, stop - generated);
            if (generated == 0) n = 1;

            batch_latents.resize(static_cast<size_t>(n) * Ldim);
            int actual_n = 0;
            bool hit_eos_in_batch = false;

            for (int bi = 0; bi < n; ++bi) {
                int step = generated + bi;
                impl_->input_linear.forward(*impl_->pool, prev.data(), 1, step_in.data());
                for (int i = 0; i < D; ++i) step_in[static_cast<size_t>(i)] += impl_->conditions[static_cast<size_t>(i)];

                impl_->flow_lm.forward(*impl_->pool, step_in, 1, offset + step, caches);
                impl_->out_norm.forward(step_in.data(), 1, h_norm.data());

                float eos_logit = 0.0f;
                impl_->out_eos.forward(*impl_->pool, h_norm.data(), 1, &eos_logit);

                for (int i = 0; i < Ldim; ++i) {
                    noise[static_cast<size_t>(i)] = (noise_std > 0.0f) ? norm_dist(rng) : 0.0f;
                }
                impl_->flow_head.sample(*impl_->pool, h_norm.data(), noise.data(), latent_out.data());
                prev = latent_out;

                // De-normalize latent for Mimi: z = latent * emb_std + emb_mean
                float* z_dst = batch_latents.data() + static_cast<size_t>(bi) * Ldim;
                for (int i = 0; i < Ldim; ++i) {
                    z_dst[i] = latent_out[static_cast<size_t>(i)] * impl_->emb_std[static_cast<size_t>(i)] +
                               impl_->emb_mean[static_cast<size_t>(i)];
                }
                actual_n++;

                if (!hit_eos_in_batch && eos_logit > cfg_.eos_threshold) {
                    hit_eos_in_batch = true;
                    stop = std::min(stop, generated + bi + 1 + frames_after_eos);
                }
                if (generated + actual_n >= stop) break;
            }

            if (actual_n > 0) {
                auto samples = impl_->mimi.decode(*impl_->pool, mimi_state, batch_latents.data(), actual_n);
                chunk_pcm.insert(chunk_pcm.end(), samples.begin(), samples.end());
                generated += actual_n;
                total_frames += actual_n;
            }
        }

        if (!chunk_pcm.empty()) {
            apply_edge_fades(chunk_pcm, 96);
            if (!full_pcm.empty()) {
                // Short natural pause between Phonon chunks
                full_pcm.insert(full_pcm.end(), static_cast<size_t>(kSampleRate * 0.14), 0.0f);
            }
            full_pcm.insert(full_pcm.end(), chunk_pcm.begin(), chunk_pcm.end());
        }
    }

    if (full_pcm.empty()) {
        res.error = "Phonon generated zero audio samples.";
        return res;
    }

    if (std::fabs(req.speed - 1.0f) >= 0.02f) {
        full_pcm = time_stretch_wsola(full_pcm, req.speed, kSampleRate);
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.ok = true;
    res.pcm_24k = std::move(full_pcm);
    res.frames_generated = total_frames;
    res.elapsed_ms = std::chrono::duration<double>(t1 - t0).count() * 1000.0;
    res.audio_sec = static_cast<double>(res.pcm_24k.size()) / static_cast<double>(kSampleRate);
    return res;
}

} // namespace haven_voice
