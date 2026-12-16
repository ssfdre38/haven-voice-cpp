// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// haven-voice-cli: Bare-Metal ISO C++20 Sovereign Neural Speech CLI

#include "haven_voice/audio_dsp.hpp"
#include "haven_voice/voice_engine.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

static void print_usage() {
    std::cout
        << "haven-voice-cli v" HAVEN_VOICE_VERSION " (ISO C++20 Bare-Metal Neural Speech Engine)\n"
        << "Usage:\n"
        << "  haven-voice-cli --text \"Hello world\" --voice ash --out speech.wav [options]\n"
        << "Options:\n"
        << "  --text <str>          Text to synthesize\n"
        << "  --voice <name|recipe> Voice name, preset (ash, daniel, ava, haven) or blend (0.65*af_heart+0.35*af_bella)\n"
        << "  --speed <float>       Speaking rate 0.5..2.0 (default: 1.0)\n"
        << "  --out <path>          Output 24kHz WAV path (default: haven_voice.wav)\n"
        << "  --models-dir <dir>    Directory containing kokoro-v1.0.int8.onnx, voices-v1.0.bin & onnxruntime\n"
        << "  --threads <int>       CPU inference threads (default: auto)\n"
        << "  --list-voices         List all loaded studio voices and Vocal Forge custom presets\n";
}

int main(int argc, char** argv) {
    haven_voice::VoiceEngineConfig cfg;
    haven_voice::SynthesisRequest req;
    std::string out_path = "haven_voice.wav";
    bool list_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (arg == "--help" || arg == "-h") { print_usage(); return 0; }
        else if (arg == "--text" || arg == "-t") req.text = next();
        else if (arg == "--voice" || arg == "-v") req.voice = next();
        else if (arg == "--speed" || arg == "-s") req.speed = std::strtof(next().c_str(), nullptr);
        else if (arg == "--out" || arg == "-o") out_path = next();
        else if (arg == "--models-dir") cfg.models_dir = next();
        else if (arg == "--threads") cfg.threads = std::atoi(next().c_str());
        else if (arg == "--list-voices") list_only = true;
    }

    haven_voice::VoiceEngine engine;
    std::string err;
    if (!engine.initialize(cfg, err)) {
        std::cerr << "[haven-voice-cli] Init failed: " << err << "\n";
        return 1;
    }

    auto tel = engine.telemetry();
    std::cout << "[haven-voice-cli] Loaded Kokoro-82M (ORT " << tel.runtime_version
              << ", " << tel.base_voices << " voices, " << tel.custom_presets
              << " custom presets, AVX2=" << (tel.avx2 ? "ON" : "OFF") << ")\n";

    if (list_only) {
        for (const auto& v : engine.list_voices()) {
            std::cout << "  [" << v.engine << "] " << v.id;
            if (!v.notes.empty()) std::cout << " - " << v.notes;
            std::cout << "\n";
        }
        return 0;
    }

    if (req.text.empty()) {
        print_usage();
        return 1;
    }

    auto res = engine.synthesize(req);
    if (!res.ok) {
        std::cerr << "[haven-voice-cli] Synthesis error: " << res.error << "\n";
        return 1;
    }

    if (!haven_voice::write_wav_file(out_path, res.pcm_24k, haven_voice::VoiceEngine::kSampleRate, err)) {
        std::cerr << "[haven-voice-cli] Write error: " << err << "\n";
        return 1;
    }

    double rtf = (res.audio_sec > 1e-4) ? ((res.elapsed_ms / 1000.0) / res.audio_sec) : 0.0;
    std::cout << "[haven-voice-cli] Wrote " << out_path << " (" << res.audio_sec << "s @ 24kHz in "
              << res.elapsed_ms << " ms, RTF=" << rtf << "x, voice=" << res.resolved_voice << ")\n";
    return 0;
}
