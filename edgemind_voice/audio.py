"""
EdgeMindAudio: High-performance audio output wrapper for EdgeMind Voice.

Supports zero-copy conversion, base64 encoding, streaming byte chunks,
and native WAV serialization with zero external dependencies.
"""

from __future__ import annotations
import io
import wave
import base64
from pathlib import Path
from typing import Iterator, Optional, Union


class EdgeMindAudio:
    """
    Rich audio wrapper representing synthesized speech or cloned voice.
    """

    def __init__(
        self,
        raw_pcm: bytes,
        sample_rate: int = 24000,
        sample_width: int = 2,  # 16-bit PCM
        channels: int = 1,      # Mono
        voice_id: str = "default",
        text: str = "",
    ):
        self.raw_pcm = raw_pcm
        self.sample_rate = sample_rate
        self.sample_width = sample_width
        self.channels = channels
        self.voice_id = voice_id
        self.text = text
        self._wav_bytes: Optional[bytes] = None

    @property
    def duration_seconds(self) -> float:
        """Calculate the duration of the audio in seconds."""
        bytes_per_sample = self.sample_width * self.channels
        total_samples = len(self.raw_pcm) / bytes_per_sample
        return total_samples / self.sample_rate if self.sample_rate else 0.0

    @property
    def duration(self) -> float:
        """Alias for duration_seconds."""
        return self.duration_seconds

    def to_wav_bytes(self) -> bytes:
        """Serialize the raw PCM audio into a standard RIFF/WAV binary stream."""
        if self._wav_bytes is not None:
            return self._wav_bytes

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            wav_file.setnchannels(self.channels)
            wav_file.setsampwidth(self.sample_width)
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(self.raw_pcm)

        self._wav_bytes = buf.getvalue()
        return self._wav_bytes

    def save(self, destination: Union[str, Path]) -> Path:
        """Save the synthesized audio to a .wav file on disk."""
        dest = Path(destination).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.to_wav_bytes())
        return dest

    def to_base64(self) -> str:
        """Return base64-encoded string of the WAV audio data."""
        return base64.b64encode(self.to_wav_bytes()).decode("ascii")

    def to_data_uri(self) -> str:
        """Return a data URI suitable for direct playback in HTML5 <audio> elements."""
        return f"data:audio/wav;base64,{self.to_base64()}"

    def stream_chunks(self, chunk_size: int = 4096) -> Iterator[bytes]:
        """Yield audio data in byte chunks for real-time streaming over HTTP/WebSockets."""
        wav_data = self.to_wav_bytes()
        for i in range(0, len(wav_data), chunk_size):
            yield wav_data[i : i + chunk_size]

    def __repr__(self) -> str:
        return (
            f"<EdgeMindAudio voice='{self.voice_id}' "
            f"duration={self.duration_seconds:.2f}s "
            f"rate={self.sample_rate}Hz channels={self.channels}>"
        )
