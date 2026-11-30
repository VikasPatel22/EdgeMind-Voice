"""
EdgeMind Voice: High-performance local AI voice synthesis, zero-shot cloning & real-time streaming engine.
"""

from __future__ import annotations

from .engine import VoiceEngine
from .audio import EdgeMindAudio
from .cloner import VoiceCloner, VoiceProfile
from .presets import VOICE_PRESETS, get_preset, list_presets, VoicePreset
from .telemetry import probe_hardware, purge_memory, HardwareProfile

__version__ = "0.1.0"
__author__ = "EdgeMind Core Team"
__license__ = "MIT"

__all__ = [
    "VoiceEngine",
    "EdgeMindAudio",
    "VoiceCloner",
    "VoiceProfile",
    "VOICE_PRESETS",
    "VoicePreset",
    "get_preset",
    "list_presets",
    "probe_hardware",
    "purge_memory",
    "HardwareProfile",
]
