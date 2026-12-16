# 🎙️ haven-voice-cpp

**Bare-Metal ISO C++20 Sovereign Neural Speech Engine** — the third pillar of the Haven Sovereign Engine Triad alongside **`haven-cpp`** (LLM & Vision, `:11436`) and **`haven-diffusion`** (Diffusion & LoRAs, `:1235`).

Built to give both **Haven Server CS** and **Project Sanctuary** shared, zero-Python, 24 kHz studio neural speech with zero OS-SAPI robotic fallback and zero duplicate RAM footprint.

## Highlights
- **Pure ISO C++20 + AVX2/FMA SIMD (`~2.0 MB` static binaries)**: Zero Python, zero `espeak-ng`, zero ONNX SDK compile-time dependency (direct dynamic `OrtGetApiBase()` v17 C-API loader with `ORT_SEQUENTIAL`, CPU memory arena, `session.set_denormal_as_zero=1`, and x86 FTZ/DAZ hardware flags).
- **Kokoro-82M v1.0 Neural Engine (24 kHz)**: Loads all 54 studio human voices directly from `voices-v1.0.bin` with AVX2-accelerated real-time convex voice blending (`0.65*af_heart+0.35*af_bella`).
- **Live Vocal Forge Integration**: Auto-discovers and hot-reloads `custom_voices.json` presets forged in **Ash Forge / Vocal Forge** (`ash`, `daniel`, `ava`, `haven`, plus any custom blend you save).
- **Stress-Aware Clean-Room English G2P & RP Prosody**:
  - Explicit ARPAbet stress-marked lexicon + penultimate & prefix English phonology rules (`hello` → `həlˈO`, `voices` → `vˈYsɪz`, `bare-metal` → `bˈɛɹ mˈɛtəl`).
  - Automatic tech & unit normalization (`C++`, `C#`, `.NET`, `HMB`, `GGUF`, `24kHz`, currency, years, and ALL-CAPS acronyms).
  - RP `*stage action*` / `[SCENE:]` / `[SELFIE:]` stripper, native Kokoro ellipsis (`…`) pauses, and punctuation-aware sentence chunking.
- **Broadcast Studio Audio DSP**:
  - `55 Hz` DC-blocking high-pass filter, `-18 dBFS` RMS loudness leveling, **$C^1$-continuous smooth soft-knee tanh peak limiter (`-1 dBFS` ceiling, zero clipping)**, and `4 ms` raised-cosine edge fades eliminating all splice clicks.
- **OpenAI-Compatible HTTP Server (`:11440`)** with optional constant-time Bearer API key authentication (`--api-key`):
  - `GET /` — Built-in web voice tester
  - `GET /health` · `GET /api/health` · `GET /api/telemetry`
  - `GET /v1/audio/voices` · `GET /api/voices` (54 studio voices + live Vocal Forge presets)
  - `POST /v1/audio/speech` · `POST /api/tts` (`wav` / `pcm`, `speed`, custom voice names or inline blend recipes)
  - `POST /api/phonemize` (clean-room text sanitizer + Misaki IPA + token count introspection)
  - `POST /api/voices/reload` (manual preset reload trigger)

## Quick Install (Haven Suite)
Drop `haven-voice-server.exe` and `haven-voice-cli.exe` into `~/HavenSuite/bin/` (Windows: `%USERPROFILE%\HavenSuite\bin\`). Both **Haven Server CS** and **Project Sanctuary** will immediately detect the binary and expose 1-click **`▶ Start haven-voice`** / **`⏹ Stop haven-voice`** controls.

Neural weights (`kokoro-v1.0.int8.onnx`, `voices-v1.0.bin`, and `onnxruntime.dll`) are auto-discovered from:
1. `--models-dir <path>` or `HAVEN_VOICE_MODELS_DIR`
2. `~/HavenSuite/models/voices/`
3. `%LOCALAPPDATA%\VocalForge\neural\` (shared zero-copy with **Vocal Forge**)

## Build from Source
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Run
```bash
# Start standalone server on port 11440
./build/haven-voice-server --host 127.0.0.1 --port 11440

# Quick CLI synthesis (supports preset names or inline blend recipes)
./build/haven-voice-cli --voice ash --text "Haven Voice C++20 is online." --out test.wav
./build/haven-voice-cli --voice "0.60*af_heart+0.40*af_nicole" --text "Custom blend ready." --out blend.wav
```
