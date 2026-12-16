# 🎙️ haven-voice-cpp

**Bare-Metal ISO C++20 Sovereign Neural Speech Engine** — the third pillar of the Haven Sovereign Engine Triad alongside **`haven-cpp`** (LLM & Vision, `:11436`) and **`haven-diffusion`** (Diffusion & LoRAs, `:1235`).

Built to give both **Haven Server CS** and **Project Sanctuary** shared, zero-Python, 24 kHz studio neural speech with zero OS-SAPI robotic fallback and zero duplicate RAM footprint.

## Features
- **Pure ISO C++20 + AVX2/FMA SIMD**: Zero Python, zero espeak-ng, zero ONNX SDK compile-time dependency (direct dynamic `OrtGetApiBase()` v17 C-API loader).
- **Kokoro-82M v1.0 Neural Engine (24 kHz)**: Loads all 54 studio human voices directly from `voices-v1.0.bin` with AVX2-accelerated real-time convex voice blending (`0.65*af_heart+0.35*af_bella`).
- **Live Vocal Forge Integration**: Auto-discovers and hot-reloads `custom_voices.json` presets forged in **Ash Forge / Vocal Forge** (`ash`, `daniel`, `ava`, `haven`, plus any custom blend you save).
- **Clean-Room English G2P & RP Prosody**: Built-in text normalizer, ARPAbet → Misaki IPA tokenizer, RP `*action*` / `[SCENE:]` / `[SELFIE:]` stripper, sentence chunking with natural breath pauses, and broadcast loudness mastering (`55 Hz` HPF, `-18 dBFS` RMS leveling, soft-knee limiter).
- **OpenAI-Compatible HTTP Server (`:11440`)**:
  - `GET /health` · `GET /api/health` · `GET /api/telemetry`
  - `GET /v1/audio/voices` (54 studio voices + live Vocal Forge presets)
  - `POST /v1/audio/speech` (`wav` / `pcm`, `speed`, custom voice recipes)
  - `POST /api/voices/reload`
  - Built-in web voice tester on `GET /`

## Build
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Run
```bash
# Start standalone server (auto-discovers ~/HavenSuite/models/voices or LocalAppData/VocalForge/neural)
./build/haven-voice-server --host 127.0.0.1 --port 11440

# Quick CLI synthesis
./build/haven-voice-cli --voice ash --text "Haven Voice C++20 is online." --out test.wav
```
