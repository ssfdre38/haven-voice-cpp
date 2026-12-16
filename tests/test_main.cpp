// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// haven-voice-cpp Unit & Numerical Parity Tests

#include "haven_voice/audio_dsp.hpp"
#include "haven_voice/cmudict.hpp"
#include "haven_voice/g2p.hpp"
#include "haven_voice/voice_bank.hpp"
#include "haven_voice/voice_engine.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

static int g_passed = 0;

static void check(bool cond, const std::string& label) {
    if (!cond) {
        std::cerr << "FAIL: " << label << "\n";
        std::exit(1);
    }
    std::cout << "PASS: " << label << "\n";
    g_passed++;
}

int main() {
    // 1. RP tag & stage action sanitization
    std::string clean = haven_voice::sanitize_spoken_text(
        "*smiles softly* Hey Daniel! Welcome to Sanctuary. [SCENE: living room | nude | relaxing] [SELFIE: smiling]");
    check(clean == "Hey Daniel! Welcome to Sanctuary.", "Sanitize RP actions & inline tags -> '" + clean + "'");

    // 2. Number, year, tech & unit normalization
    std::string norm = haven_voice::normalize_english_text("In 2026 C++, C#, and .NET run at 24kHz and 100% local on haven.cpp.");
    check(norm.find("twenty twenty six") != std::string::npos &&
          norm.find("C plus plus") != std::string::npos &&
          norm.find("C sharp") != std::string::npos &&
          norm.find("dot net") != std::string::npos &&
          norm.find("twenty four kilohertz") != std::string::npos &&
          norm.find("one hundred percent") != std::string::npos,
          "Normalize years/tech/units -> '" + norm + "'");

    // 2b. Glued number+letter tokens (82M, 26B, 4K, AVX2), ordinals, versions, comma numbers, signed dB, currency scale
    std::string norm2 = haven_voice::normalize_english_text("Kokoro 82M, Gemma 26B, 4K, AVX2, v1.0.0, 1st 2nd 3rd 21st, 48,000 Hz, -18 dB, $5M, 3.5GHz.");
    check(norm2.find("eighty two M") != std::string::npos &&
          norm2.find("twenty six B") != std::string::npos &&
          norm2.find("four K") != std::string::npos &&
          norm2.find("AVX two") != std::string::npos &&
          norm2.find("version one point zero point zero") != std::string::npos &&
          norm2.find("first second third twenty first") != std::string::npos &&
          norm2.find("forty eight thousand hertz") != std::string::npos &&
          norm2.find("minus eighteen decibels") != std::string::npos &&
          norm2.find("five million dollars") != std::string::npos &&
          norm2.find("three point five gigahertz") != std::string::npos,
          "Normalize glued alphanumeric/ordinals/versions/units -> '" + norm2 + "'");

    // Verify 82M encodes cleanly as "eighty two M" (/ˈAti tˈu ˈɛm/), NOT fused "twoM"
    auto enc_82m = haven_voice::encode_kokoro_tokens("Kokoro 82M");
    check(enc_82m.ipa.find("t\xCB\x88u \xCB\x88\xC9\x9Bm") != std::string::npos,
          "Phonology 'Kokoro 82M' -> '" + enc_82m.ipa + "'");

    // 2c. Full embedded 124,911-word CMUdict lookup (privately, subtle, island, chaos, laughter, schedule, psychology)
    check(haven_voice::cmudict_word_count() >= 120000,
          "Embedded CMUdict word count=" + std::to_string(haven_voice::cmudict_word_count()));
    auto enc_priv = haven_voice::encode_kokoro_tokens("privately");
    check(enc_priv.ipa == "p\xC9\xB9\xCB\x88Iv\xC9\x99tli",
          "CMUdict 'privately' -> '" + enc_priv.ipa + "'");
    auto enc_subtle = haven_voice::encode_kokoro_tokens("subtle");
    check(enc_subtle.ipa.find('b') == std::string::npos && enc_subtle.ipa.find("s\xCB\x88\xCA\x8Ct") != std::string::npos,
          "CMUdict silent-b 'subtle' -> '" + enc_subtle.ipa + "'");
    auto enc_island = haven_voice::encode_kokoro_tokens("island");
    check(enc_island.ipa.find('s') == std::string::npos && enc_island.ipa.find("\xCB\x88Il") != std::string::npos,
          "CMUdict silent-s 'island' -> '" + enc_island.ipa + "'");
    auto enc_laugh = haven_voice::encode_kokoro_tokens("laughter");
    check(enc_laugh.ipa.find("f") != std::string::npos,
          "CMUdict irregular 'laughter' -> '" + enc_laugh.ipa + "'");

    // 3. Kokoro v1.0 Misaki IPA token encoding & stress placement
    auto enc = haven_voice::encode_kokoro_tokens("Hello Ash, Haven Voice is online!");
    check(enc.tokens.size() > 10 && enc.tokens.front() == 0 && enc.tokens.back() == 0 && !enc.ipa.empty(),
          "Kokoro Misaki IPA tokenization (tokens=" + std::to_string(enc.tokens.size()) + ")");

    // 3b. Stress-aware phonology: 'hello' stresses 2nd syllable, 'voices' uses /ɪz/, 'bare-metal' splits words
    auto enc_hello = haven_voice::encode_kokoro_tokens("hello");
    check(enc_hello.ipa == "h\xC9\x99l\xCB\x88O", "Stress-accurate 'hello' -> '" + enc_hello.ipa + "'");
    auto enc_voices = haven_voice::encode_kokoro_tokens("voices");
    check(enc_voices.ipa.find("s\xC9\xAAz") != std::string::npos || enc_voices.ipa.find("s\xC9\x99z") != std::string::npos,
          "Sibilant plural 'voices' -> '" + enc_voices.ipa + "'");
    auto enc_bare = haven_voice::encode_kokoro_tokens("bare-metal");
    check(enc_bare.ipa.find(' ') != std::string::npos && enc_bare.ipa.find("\xC9\x9B\xC9\xB9") != std::string::npos,
          "Hyphen split & -are vowel 'bare-metal' -> '" + enc_bare.ipa + "'");
    auto enc_ellipsis = haven_voice::encode_kokoro_tokens("Hey babe...");
    bool has_ellipsis_tok = std::find(enc_ellipsis.tokens.begin(), enc_ellipsis.tokens.end(), 10) != enc_ellipsis.tokens.end();
    check(has_ellipsis_tok, "Native Kokoro ellipsis token (10) emitted for '...'");

    // 4. Sentence splitting for long passages
    std::string long_text = "First sentence is here and clear. Second sentence follows naturally with warmth! Third sentence finishes cleanly?";
    auto sents = haven_voice::split_sentences(long_text, 60);
    check(sents.size() == 3, "Sentence chunking split count=" + std::to_string(sents.size()));

    // 5. Broadcast mastering, C1 soft-knee smoothness & 16-bit WAV RIFF header
    std::vector<float> ramp(2400);
    for (size_t i = 0; i < ramp.size(); ++i)
        ramp[i] = 0.05f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 24000.0f);
    haven_voice::apply_broadcast_mastering(ramp, 24000);
    // Verify raised-cosine edge fades start/end at zero (zero click) and no sample exceeds -1 dBFS ceiling
    float max_abs = 0.0f;
    for (float s : ramp) max_abs = std::max(max_abs, std::fabs(s));
    check(std::fabs(ramp.front()) < 1e-5f && std::fabs(ramp.back()) < 1e-5f && max_abs <= 0.90f,
          "Zero-click edge fades & soft-knee ceiling (peak=" + std::to_string(max_abs) + ")");

    auto wav = haven_voice::encode_wav_16bit(ramp, 24000);
    check(wav.size() == 44 + ramp.size() * 2 && wav[0] == 'R' && wav[1] == 'I' && wav[2] == 'F' && wav[3] == 'F' &&
          wav[8] == 'W' && wav[9] == 'A' && wav[10] == 'V' && wav[11] == 'E',
          "Broadcast mastering & 24kHz WAV RIFF encoding (" + std::to_string(wav.size()) + " bytes)");

    // 6. Live Kokoro-82M neural synthesis test if local pack is installed
    auto neural_dir = haven_voice::VoiceEngine::discover_neural_dir({});
    haven_voice::VoiceEngine engine;
    std::string err;
    if (engine.initialize(haven_voice::VoiceEngineConfig{neural_dir, 0, true}, err)) {
        auto tel = engine.telemetry();
        check(tel.base_voices >= 50 && tel.custom_presets >= 4,
              "Loaded Kokoro voice bank (" + std::to_string(tel.base_voices) + " base + " + std::to_string(tel.custom_presets) + " presets)");

        auto synth = engine.synthesize(haven_voice::SynthesisRequest{
            "*smiles warmly* Haven Voice C++20 is online and running 100% locally on your hardware.",
            "ash", 1.0f, true, true
        });
        check(synth.ok && synth.pcm_24k.size() > 12000,
              "Live neural synthesis ('ash'): " + std::to_string(synth.audio_sec) + "s in " + std::to_string(synth.elapsed_ms) + " ms");

        // Verify non-silent audio energy
        double sum_sq = 0.0;
        for (float s : synth.pcm_24k) sum_sq += static_cast<double>(s) * s;
        double rms = std::sqrt(sum_sq / static_cast<double>(synth.pcm_24k.size()));
        check(rms > 0.02 && rms < 0.5, "Broadcast-mastered neural speech RMS=" + std::to_string(rms));
    } else {
        std::cout << "INFO: Skipping live Kokoro ONNX synthesis test (pack not found: " << err << ")\n";
    }

    std::cout << "ALL_" << g_passed << "_HAVEN_VOICE_TESTS_PASSED\n";
    return 0;
}
