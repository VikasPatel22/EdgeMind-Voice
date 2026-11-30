"""Unit tests for EdgeMind Voice synthesis, cloning, and streaming."""

import io
import wave
import struct
import tempfile
import unittest
from pathlib import Path

from edgemind_voice import (
    VoiceEngine,
    EdgeMindAudio,
    VoiceCloner,
    VoiceProfile,
    list_presets,
    get_preset,
    probe_hardware,
    purge_memory,
)


def create_mock_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 24000) -> bytes:
    """Generate mock 16-bit PCM mono audio bytes."""
    num_samples = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # 150 Hz tone
        raw_samples = [int(10000.0 * (i % 160) / 160) for i in range(num_samples)]
        data = struct.pack(f"<{num_samples}h", *raw_samples)
        wf.writeframes(data)
    return buf.getvalue()


class TestEdgeMindVoice(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp_dir.name)
        self.engine = VoiceEngine(sample_rate=24000)

    def tearDown(self):
        self.engine.unload()
        self.temp_dir.cleanup()

    def test_audio_wrapper(self):
        pcm = b"\x00\x00" * 24000  # 1 second of silence at 24kHz 16-bit
        audio = EdgeMindAudio(raw_pcm=pcm, sample_rate=24000, voice_id="test")

        self.assertAlmostEqual(audio.duration_seconds, 1.0, places=2)
        wav_bytes = audio.to_wav_bytes()
        self.assertTrue(wav_bytes.startswith(b"RIFF"))

        b64 = audio.to_base64()
        self.assertIsInstance(b64, str)
        self.assertTrue(len(b64) > 100)

        data_uri = audio.to_data_uri()
        self.assertTrue(data_uri.startswith("data:audio/wav;base64,"))

        # Save to disk
        out_file = self.workspace / "test.wav"
        saved = audio.save(out_file)
        self.assertTrue(saved.exists())
        self.assertEqual(saved.stat().st_size, len(wav_bytes))

    def test_presets_generation(self):
        voices = ["male_deep", "female_pro", "ai_robot", "child"]
        for v in voices:
            audio = self.engine.generate("Hello world, EdgeMind Voice synthesis test.", voice=v)
            self.assertGreater(audio.duration_seconds, 0.2)
            self.assertEqual(audio.voice_id, v)
            self.assertTrue(len(audio.to_wav_bytes()) > 44)

    def test_streaming_chunks(self):
        chunks = list(self.engine.stream("Streaming live voice chunks over WebSocket.", voice="male_casual", chunk_size=2048))
        self.assertGreater(len(chunks), 1)
        total_streamed = sum(len(c) for c in chunks)
        self.assertGreater(total_streamed, 2048)

    def test_voice_cloner_from_bytes(self):
        ref_bytes = create_mock_wav_bytes(duration_sec=1.5)
        cloner = VoiceCloner()
        profile = cloner.clone_from_bytes(ref_bytes, speaker_name="test_speaker")

        self.assertEqual(profile.speaker_name, "test_speaker")
        self.assertGreater(profile.fundamental_pitch_hz, 50.0)
        self.assertGreater(profile.formant_shift, 0.0)

        # Test profile save and load
        profile_path = self.workspace / "speaker.json"
        profile.save(profile_path)
        self.assertTrue(profile_path.exists())

        loaded = VoiceProfile.load(profile_path)
        self.assertEqual(loaded.speaker_name, "test_speaker")
        self.assertEqual(loaded.fundamental_pitch_hz, profile.fundamental_pitch_hz)

    def test_clone_and_generate(self):
        ref_wav = self.workspace / "sample_voice.wav"
        ref_wav.write_bytes(create_mock_wav_bytes(duration_sec=1.0))

        audio = self.engine.clone("Cloned speech test.", reference_audio=ref_wav, speaker_name="alex")
        self.assertIn("cloned_alex", audio.voice_id)
        self.assertGreater(audio.duration_seconds, 0.2)

    def test_hardware_probe_and_memory_purge(self):
        hw = probe_hardware()
        self.assertIn(hw.device, ["cuda", "mps", "cpu"])
        purge_memory()
        self.engine.unload()


if __name__ == "__main__":
    unittest.main()
