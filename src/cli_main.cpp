// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// haven-voice-cli: Bare-Metal ISO C++20 Multi-Model Sovereign Neural Speech CLI

#include "haven_voice/audio_dsp.hpp"
#include "haven_voice/voice_engine.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

static void print_usage() {
    std::cout
        << "haven-voice-cli v" HAVEN_VOICE_VERSION " (ISO C++20 Multi-Model Sovereign Neural Speech Engine)\n"
        << "Usage:\n"
        << "  haven-voice-cli --text \"Hello world\" --voice Harper --out speech.wav [options]\n"
        << "Options:\n"
        << "  --text <str>              Text to synthesize\n"
        << "  --model <name>            Backend: auto | phonon | kokoro | piper (default: auto)\n"
        << "  --voice <name|recipe>     Voice name (Harper, Zoey, ash, af_heart) or Kokoro blend\n"
        << "  --speed <float>           Speaking rate 0.5..2.0 (default: 1.0)\n"
        << "  --temp <float>            Phonon sampling temperature (default: checkpoint 0.3)\n"
        << "  --seed <int>              Deterministic RNG seed for Phonon (default: -1 random)\n"
        << "  --out <path>              Output 24kHz WAV path (default: haven_voice.wav)\n"
        << "  --models-dir <dir>        Kokoro-82M neural directory\n"
        << "  --phonon-dir <path>       Phonon HF directory or Ollama manifest file\n"
        << "  --phonon-voices-dir <dir> Extra Phonon *.safetensors voice directory\n"
        << "  --piper-dir <dir>         Piper VITS *.onnx + *.onnx.json directory\n"
        << "  --threads <int>           CPU inference threads (default: auto)\n"
        << "  --list-models             List all loaded voice backends\n"
        << "  --list-voices             List all loaded voices across Phonon, Kokoro & Piper\n";
}

int main(int argc, char** argv) {
    haven_voice::VoiceEngineConfig cfg;
    haven_voice::SynthesisRequest req;
    std::string out_path = "haven_voice.wav";
    bool list_voices = false;
    bool list_models = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (arg == "--help" || arg == "-h") { print_usage(); return 0; }
        else if (arg == "--text" || arg == "-t") req.text = next();
        else if (arg == "--model" || arg == "-m") req.model = next();
        else if (arg == "--voice" || arg == "-v") req.voice = next();
        else if (arg == "--speed" || arg == "-s") req.speed = std::strtof(next().c_str(), nullptr);
        else if (arg == "--temp") req.temperature = std::strtof(next().c_str(), nullptr);
        else if (arg == "--seed") req.seed = std::strtoll(next().c_str(), nullptr, 10);
        else if (arg == "--out" || arg == "-o") out_path = next();
        else if (arg == "--models-dir") cfg.models_dir = next();
        else if (arg == "--phonon-dir") cfg.phonon_source = next();
        else if (arg == "--phonon-voices-dir") cfg.phonon_voice_dirs.emplace_back(next());
        else if (arg == "--piper-dir") cfg.piper_dir = next();
        else if (arg == "--threads") cfg.threads = std::atoi(next().c_str());
        else if (arg == "--list-voices") list_voices = true;
        else if (arg == "--list-models") list_models = true;
    }

    haven_voice::VoiceEngine engine;
    std::string err;
    if (!engine.initialize(cfg, err)) {
        std::cerr << "[haven-voice-cli] Init failed: " << err << "\n";
        return 1;
    }

    auto tel = engine.telemetry();
    std::cout << "[haven-voice-cli] v" HAVEN_VOICE_VERSION " online ("
              << "Phonon=" << (tel.phonon_loaded ? std::to_string(tel.phonon_voices) + "v" : "off")
              << ", Kokoro=" << (tel.kokoro_loaded ? std::to_string(tel.base_voices) + "+" + std::to_string(tel.custom_presets) : "off")
              << ", Piper=" << (tel.piper_loaded ? std::to_string(tel.piper_voices) + "v" : "off")
              << ", AVX2=" << (tel.avx2 ? "ON" : "OFF") << ")\n";

    if (list_models) {
        for (const auto& m : engine.list_models()) {
            std::cout << "  [" << m.id << "] " << m.name << " (" << m.runtime << ", " << m.voices_count << " voices) -> " << m.source_path << "\n";
        }
        if (!list_voices) return 0;
    }

    if (list_voices) {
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
              << res.elapsed_ms << " ms, RTF=" << rtf << "x, backend=" << res.backend
              << ", voice=" << res.resolved_voice << ")\n";
    return 0;
}
