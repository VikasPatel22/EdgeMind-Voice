"""
CLI entry point for EdgeMind Voice.
"""

from __future__ import annotations
import sys
import time
import argparse
from pathlib import Path

from .engine import VoiceEngine
from .presets import list_presets


def benchmark_suite(iterations: int = 10) -> None:
    """Run an empirical latency benchmark for speech generation."""
    print(f"=== Running EdgeMind Voice Empirical Latency Benchmark ({iterations} iterations) ===")
    engine = VoiceEngine()
    test_phrase = "Autonomous AI agents execute surgical diffs with zero hallucinations."

    t0 = time.perf_counter()
    total_audio_duration = 0.0

    for _ in range(iterations):
        audio = engine.generate(test_phrase, voice="male_deep")
        total_audio_duration += audio.duration_seconds

    elapsed = time.perf_counter() - t0
    p50_latency = (elapsed / iterations) * 1000.0
    rtf = elapsed / total_audio_duration if total_audio_duration else 0.0

    print(f"[OK] P50 Generation Latency: {p50_latency:.2f} ms")
    print(f"[OK] Real-Time Factor (RTF): {rtf:.4f}x (Lower is faster, <1.0 is faster-than-realtime)")
    print(f"[OK] Audio Throughput:       {(total_audio_duration / elapsed):.1f}x real-time speed")
    print("=== Benchmark Finished Successfully ===")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="edgemind-voice",
        description="High-Performance Local AI Voice Synthesis & Zero-Shot Cloning Engine",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Synthesize voice from text")
    gen_parser.add_argument("text", type=str, help="Text to speak")
    gen_parser.add_argument("--voice", "-v", type=str, default="female_pro", help="Voice preset ID")
    gen_parser.add_argument("--output", "-o", type=str, default="output.wav", help="Output WAV path")
    gen_parser.add_argument("--speed", "-s", type=float, default=1.0, help="Speech rate multiplier")

    # Clone command
    clone_parser = subparsers.add_parser("clone", help="Clone voice from reference audio")
    clone_parser.add_argument("text", type=str, help="Text to speak")
    clone_parser.add_argument("--reference", "-r", type=str, required=True, help="Reference audio WAV file")
    clone_parser.add_argument("--output", "-o", type=str, default="cloned.wav", help="Output WAV path")
    clone_parser.add_argument("--speaker", type=str, default=None, help="Speaker name identifier")

    # Voices command
    subparsers.add_parser("voices", help="List all available voice presets")

    # Benchmark command
    bench_parser = subparsers.add_parser("benchmark", help="Run latency benchmark")
    bench_parser.add_argument("--iterations", "-n", type=int, default=10, help="Number of benchmark iterations")

    args = parser.parse_args()

    if args.subcommand == "generate":
        engine = VoiceEngine()
        audio = engine.generate(args.text, voice=args.voice, speed=args.speed)
        saved = audio.save(args.output)
        print(f"[OK] Audio saved to {saved} ({audio.duration_seconds:.2f}s)")
    elif args.subcommand == "clone":
        engine = VoiceEngine()
        try:
            audio = engine.clone(args.text, reference_audio=args.reference, speaker_name=args.speaker)
            saved = audio.save(args.output)
            print(f"[OK] Cloned audio saved to {saved} ({audio.duration_seconds:.2f}s)")
        except Exception as e:
            print(f"[FAIL] Error cloning voice: {e}", file=sys.stderr)
            sys.exit(1)
    elif args.subcommand == "voices":
        presets = list_presets()
        print(f"=== Available EdgeMind Voice Presets ({len(presets)}) ===\n")
        for p in presets:
            print(f"• {p['name']} (ID: '{p['id']}', Gender: {p['gender']})")
            print(f"  {p['description']}\n")
    elif args.subcommand == "benchmark":
        benchmark_suite(iterations=args.iterations)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
