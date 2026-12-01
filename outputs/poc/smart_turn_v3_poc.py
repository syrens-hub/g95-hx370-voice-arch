#!/usr/bin/env python3
"""P1 PoC: Pipecat Smart Turn v3 semantic end-of-turn detection.

Run on HX370 (or any Linux host) with:

    pip install pipecat-ai==1.17.0
    python smart_turn_v3_poc.py audio.wav

The analyzer expects 16 kHz mono signed 16-bit PCM. This PoC converts WAV
files with ffmpeg and feeds 40 ms chunks to the analyzer. In production the
`is_speech` flag must come from VAD; this PoC marks all chunks as speech.
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import tempfile
import time
from pathlib import Path

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3


def to_s16le(path: Path) -> tuple[bytes, int]:
    """Decode any ffmpeg-supported audio to 16 kHz mono s16le."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
        check=True,
        stdout=subprocess.PIPE,
    )
    return proc.stdout, 16000


async def analyze(path: Path, cpu_count: int) -> None:
    raw, sample_rate = to_s16le(path)
    analyzer = LocalSmartTurnAnalyzerV3(sample_rate=sample_rate, cpu_count=cpu_count)

    # 40 ms at 16 kHz, 16-bit mono.
    chunk_bytes = int(sample_rate * 0.04) * 2
    started = time.time()
    for offset in range(0, len(raw), chunk_bytes):
        analyzer.append_audio(raw[offset : offset + chunk_bytes], True)
    state, metrics = await analyzer.analyze_end_of_turn()
    elapsed_ms = (time.time() - started) * 1000

    print(f"file={path.name}")
    print(f"audio_s={len(raw) / 2 / sample_rate:.2f}")
    print(f"state={state.name}")
    print(f"probability={getattr(metrics, 'probability', None)}")
    print(f"e2e_ms={getattr(metrics, 'e2e_processing_time_ms', None):.1f}")
    print(f"wall_ms={elapsed_ms:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path, help="WAV/MP3/etc. audio file")
    parser.add_argument("--cpu-count", type=int, default=2)
    args = parser.parse_args()
    asyncio.run(analyze(args.audio, args.cpu_count))


if __name__ == "__main__":
    main()
