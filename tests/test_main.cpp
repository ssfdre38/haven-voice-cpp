// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// haven-voice-cpp Unit & Numerical Parity Tests

#include "haven_voice/audio_dsp.hpp"
#include "haven_voice/g2p.hpp"
#include "haven_voice/voice_bank.hpp"
#include "haven_voice/voice_engine.hpp"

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

    // 2. Number, year, and unit normalization
    std::string norm = haven_voice::normalize_english_text("In 2026 we run at 24kHz and 100% local.");
    check(norm.find("twenty twenty six") != std::string::npos &&
          norm.find("twenty four kilohertz") != std::string::npos &&
          norm.find("one hundred percent") != std::string::npos,
          "Normalize years/units -> '" + norm + "'");

    // 3. Kokoro v1.0 Misaki IPA token encoding
    auto enc = haven_voice::encode_kokoro_tokens("Hello Ash, Haven Voice is online!");
    check(enc.tokens.size() > 10 && enc.tokens.front() == 0 && enc.tokens.back() == 0 && !enc.ipa.empty(),
          "Kokoro Misaki IPA tokenization (tokens=" + std::to_string(enc.tokens.size()) + ")");

    // 4. Sentence splitting for long passages
    std::string long_text = "First sentence is here and clear. Second sentence follows naturally with warmth! Third sentence finishes cleanly?";
    auto sents = haven_voice::split_sentences(long_text, 60);
    check(sents.size() == 3, "Sentence chunking split count=" + std::to_string(sents.size()));

    // 5. Broadcast mastering & 16-bit WAV RIFF header
    std::vector<float> sine(2400);
    for (size_t i = 0; i < sine.size(); ++i)
        sine[i] = 0.05f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 24000.0f);
    haven_voice::apply_broadcast_mastering(sine, 24000);
    auto wav = haven_voice::encode_wav_16bit(sine, 24000);
    check(wav.size() == 44 + sine.size() * 2 && wav[0] == 'R' && wav[1] == 'I' && wav[2] == 'F' && wav[3] == 'F' &&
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
