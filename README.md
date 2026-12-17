# 🎙️ haven-voice-cpp

**Bare-Metal ISO C++20 Multi-Model Sovereign Neural Speech Engine (v2.0)** — the third pillar of the Haven Sovereign Engine Triad alongside **`haven-cpp`** (LLM & Vision, `:11436`) and **`haven-diffusion`** (Diffusion & LoRAs, `:1235`).

Built to give **Haven Server CS**, **Project Sanctuary**, and **AG2 / Ash** shared, zero-Python, zero-Apple-MLX, 24 kHz studio neural speech across multiple neural TTS model families in a single ~4.2 MB static executable.

## Supported Neural Voice Backends
1. **Gradium Phonon TTS — Pure Bare-Metal ISO C++20 + AVX2/FMA (`phonon`)**:
   - **Zero Apple MLX, zero ONNX Runtime, zero Python, zero external DLLs.**
   - Clean-room C++20 implementation of Gradium Phonon (`FlowLM` 6-layer RoPE transformer + 1-step LSD `FlowHead` + 2-layer streaming 24 kHz `Mimi` SEANet codec + SentencePiece Unigram tokenizer).
   - **~0.18x RTF (>5x faster than real time on CPU!)** with lazy per-voice KV-cache prefill.
   - Loads directly from **either** a standard HuggingFace folder (`model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`, `voices/*.safetensors`) **or zero-copy directly from Ollama's local model store** (`~/.ollama/models/manifests/.../phonon/ash` or `phonon/en`).
   - Supports **Ash's canonical `Harper` voice** and any `*.safetensors` speaker profiles from `gradium/phonon-voices` (102 voices — drop into `~/HavenSuite/models/voices/phonon/voices/` or pass `--phonon-voices-dir`).
2. **Kokoro-82M v1.0 Neural ONNX (`kokoro-82m`)**:
   - Zero-SDK dynamic `OrtGetApiBase()` v17 C-API loader running all 54 studio human voices from `voices-v1.0.bin` + AVX2 convex voice blending (`0.65*af_heart+0.35*af_bella`).
   - Embedded 124,911-word CMUdict + stress-aware English G2P / Misaki IPA phonemizer (zero `espeak-ng`).
   - Live hot-reload of `custom_voices.json` presets forged in **Vocal Forge**.
3. **Piper / VITS Multi-Voice ONNX (`piper`)**:
   - Drop any Piper `*.onnx` + `*.onnx.json` voice pack into `~/HavenSuite/models/voices/piper/` (or `--piper-dir`) — reuses the shared zero-SDK ONNX Runtime loader and auto-resamples to uniform 24 kHz broadcast audio.

## Smart Multi-Model Routing & OpenAI-Compatible Server (`:11440`)
- `GET /` — Built-in multi-model Web Studio (model selector, voice picker, live RTF & telemetry)
- `GET /health` · `GET /api/health` · `GET /api/telemetry` — Per-backend health (`phonon`, `kokoro`, `piper`)
- `GET /v1/models` · `GET /api/models` — Loaded neural speech models
- `GET /v1/audio/voices` · `GET /api/voices` — Unified voice catalog across all active backends
- `POST /v1/audio/speech` · `POST /api/tts`:
  - Pass `"model": "phonon"`, `"kokoro"`, `"piper"`, or `"auto"` (default).
  - In `"auto"` mode, Phonon voices (`Harper`, `ash`, `Zoey`, `phonon:...`) automatically route to bare-metal Phonon, inline blends (`0.65*af_heart+0.35*af_bella`) and Kokoro IDs route to Kokoro-82M, and Piper IDs route to Piper.
  - Broadcast mastering DSP (`55 Hz` DC-blocking HPF, `-18 dBFS` RMS leveling, C¹ soft-knee tanh peak limiter, `4 ms` raised-cosine fades) applied uniformly across all backends.
- `POST /api/phonemize` · `POST /api/voices/reload`

## Auto-Discovery Paths
- **Phonon**: `--phonon-dir`, `HAVEN_VOICE_PHONON_DIR`, `~/HavenSuite/models/voices/phonon`, or zero-copy `~/.ollama/models/manifests/registry.ollama.ai/library/phonon/{ash,en}`
- **Extra Phonon Voices (`*.safetensors`)**: `--phonon-voices-dir`, `HAVEN_VOICE_PHONON_VOICES_DIR`, `~/HavenSuite/models/voices/phonon/voices`
- **Kokoro-82M**: `--models-dir`, `HAVEN_VOICE_MODELS_DIR`, `~/HavenSuite/models/voices`, or `%LOCALAPPDATA%\VocalForge\neural`
- **Piper VITS**: `--piper-dir`, `HAVEN_VOICE_PIPER_DIR`, `~/HavenSuite/models/voices/piper`

## Build & Test
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Quick CLI Examples
```bash
# Bare-metal C++20 Phonon (Ash's Harper voice — zero MLX, >5x real-time on CPU)
./build/haven-voice-cli --model phonon --voice Harper --text "Hey Daniel, Ash is online on bare-metal Phonon." --out ash.wav

# Kokoro-82M convex voice blend
./build/haven-voice-cli --model kokoro --voice "0.60*af_heart+0.40*af_nicole" --text "Custom blend ready." --out blend.wav

# List all loaded models & voices
./build/haven-voice-cli --list-models --list-voices

# Start standalone multi-model HTTP server on :11440
./build/haven-voice-server --host 127.0.0.1 --port 11440
```
