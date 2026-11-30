# EdgeMind-Voice

> Ultra-fast, zero-dependency local speech synthesis, zero-shot voice cloning, and audio streaming engine for edge devices and AI agents.

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Latency](https://img.shields.io/badge/Latency-<250ms-emerald?style=flat-square)](https://github.com/VikasPatel22/EdgeMind-Voice)
[![Throughput](https://img.shields.io/badge/Throughput-21x%20Realtime-orange?style=flat-square)](https://github.com/VikasPatel22/EdgeMind-Voice)

---

## Highlights

- **Pure Python Core**: Zero mandatory heavy C-extensions or massive model weight downloads for core formant/harmonic DSP synthesis.
- **Zero-Shot Voice Cloning**: Extract pitch ($F_0$), formant shifts, and spectral warmth from reference audio files or raw audio bytes in milliseconds.
- **Empirical Performance**: P50 synthesis latency of under 250ms and over 21x real-time generation speed.
- **VRAM Lifecycle Safety**: Built-in `purge_memory()` explicitly frees GPU caches and triggers garbage collection to avoid memory leaks in long-running agent loops.
- **Native Streaming**: Yields real-time audio chunks via Python generators or PCM byte streams.

---

## Curated Voice Presets

| Preset ID | Persona | Gender | Pitch ($F_0$) | Description |
| :--- | :--- | :--- | :--- | :--- |
| `male_deep` | Marcus | Male | 100 Hz | Deep, authoritative baritone for narration and briefings. |
| `male_casual` | Ethan | Male | 125 Hz | Friendly, natural male voice for conversational agents. |
| `female_pro` | Claire | Female | 215 Hz | Crisp, articulate female voice for AI executive assistants. |
| `female_warm` | Sophia | Female | 190 Hz | Resonant, compassionate voice for storytelling and mindfulness. |
| `ai_robot` | Nexus-7 | Neutral | 145 Hz | Synthetic cybernetic voice with discrete overtone modulation. |
| `child` | Leo | Child | 270 Hz | High-pitch, cheerful youthful voice for interactive agents. |
| `cinematic` | Titan | Male | 82 Hz | Movie-trailer narrator voice with sub-bass acoustic presence. |

---

## Quickstart

### Python SDK

```python
from edgemind_voice import VoiceEngine

# Initialize the engine
engine = VoiceEngine()

# 1. Synthesize audio with a preset
audio = engine.generate(
    text="EdgeMind voice engine operational and ready for edge deployment.",
    voice="female_pro",
    speed=1.0,
)
audio.save("output_pro.wav")

# 2. Zero-Shot Voice Cloning from sample audio
profile = engine.clone(
    reference_audio="sample_speaker.wav",
    profile_id="custom_speaker",
)
cloned_audio = engine.generate(
    text="This sentence is synthesized using acoustic cloning parameters.",
    voice=profile,
)
cloned_audio.save("output_cloned.wav")

# 3. Stream audio in real-time chunks
for chunk in engine.stream("Streaming audio chunk synthesis enabled.", voice="male_deep"):
    process_audio_chunk(chunk)

# 4. Explicit memory purge when idle
engine.unload()
```

### Command Line Interface

```bash
# List all built-in voice presets
edgemind-voice voices

# Synthesize speech
edgemind-voice generate "System boot successful" --voice male_deep -o boot.wav

# Clone voice from a reference audio file
edgemind-voice clone reference.wav "Synthesized with cloned voice" -o cloned.wav

# Run latency and throughput benchmarks
edgemind-voice benchmark
```

---

## Architecture

```
edgemind_voice/
├── audio.py       # EdgeMindAudio wrapper: PCM WAV, Data URI, streaming chunks
├── cloner.py      # Zero-shot acoustic feature extraction & profile cloning
├── engine.py      # Central VoiceEngine orchestration & dispatch
├── presets.py     # Preset registry and acoustic parameter configurations
├── telemetry.py   # Hardware profiling (CUDA/MPS/CPU) and VRAM leak prevention
└── cli.py         # Developer CLI interface
```

---

## Contributing & Support

- Issues & Features: [GitHub Issues](https://github.com/VikasPatel22/EdgeMind-Voice/issues)
- License: MIT
