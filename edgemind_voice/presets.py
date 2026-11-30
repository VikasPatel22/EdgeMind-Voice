"""
Curated voice presets and acoustic profiles for EdgeMind Voice.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Any


@dataclass
class VoicePreset:
    """Acoustic profile and synthesis parameters for a preset voice."""
    id: str
    name: str
    gender: str  # male, female, neutral, child
    pitch: float  # Base pitch modulation factor
    speed: float  # Speech rate multiplier
    timbre_warmth: float  # Harmonic warmth (0.0 to 1.0)
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "gender": self.gender,
            "pitch": self.pitch,
            "speed": self.speed,
            "timbre_warmth": self.timbre_warmth,
            "description": self.description,
        }


VOICE_PRESETS: Dict[str, VoicePreset] = {
    "male_deep": VoicePreset(
        id="male_deep",
        name="Marcus (Deep Baritone)",
        gender="male",
        pitch=0.82,
        speed=0.95,
        timbre_warmth=0.9,
        description="Deep, authoritative baritone voice suited for audiobooks, documentaries, and narration.",
    ),
    "male_casual": VoicePreset(
        id="male_casual",
        name="Ethan (Casual Conversational)",
        gender="male",
        pitch=1.0,
        speed=1.05,
        timbre_warmth=0.7,
        description="Energetic, friendly, and natural male voice for conversational agents and podcasts.",
    ),
    "female_pro": VoicePreset(
        id="female_pro",
        name="Claire (Professional Assistant)",
        gender="female",
        pitch=1.28,
        speed=1.0,
        timbre_warmth=0.8,
        description="Crisp, articulate, and trustworthy female voice suited for AI executive assistants and briefings.",
    ),
    "female_warm": VoicePreset(
        id="female_warm",
        name="Sophia (Warm & Expressive)",
        gender="female",
        pitch=1.22,
        speed=0.98,
        timbre_warmth=0.95,
        description="Soft, compassionate, and resonant female voice for mindfulness, storytelling, and companion agents.",
    ),
    "ai_robot": VoicePreset(
        id="ai_robot",
        name="Nexus-7 (Cybernetic Synthetic)",
        gender="neutral",
        pitch=0.92,
        speed=1.1,
        timbre_warmth=0.2,
        description="Clean, resonant cybernetic voice with discrete harmonic overtones for sci-fi HUDs and robotic agents.",
    ),
    "child": VoicePreset(
        id="child",
        name="Leo (Youthful & Bright)",
        gender="child",
        pitch=1.55,
        speed=1.15,
        timbre_warmth=0.6,
        description="Bright, cheerful, and light-toned youthful voice for educational and interactive storytelling.",
    ),
    "cinematic": VoicePreset(
        id="cinematic",
        name="Titan (Cinematic Narrator)",
        gender="male",
        pitch=0.75,
        speed=0.9,
        timbre_warmth=1.0,
        description="Ultra-deep, resonant movie-trailer narrator voice with rich low-end presence.",
    ),
}


def list_presets() -> List[Dict[str, Any]]:
    """Return list of all available voice preset definitions."""
    return [p.to_dict() for p in VOICE_PRESETS.values()]


def get_preset(preset_id: str) -> VoicePreset:
    """Retrieve a preset definition by ID, falling back to 'female_pro'."""
    return VOICE_PRESETS.get(preset_id.lower(), VOICE_PRESETS["female_pro"])
