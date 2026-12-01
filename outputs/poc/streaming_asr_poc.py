#!/usr/bin/env python3
"""P1 PoC: sherpa-onnx online Zipformer2 CTC streaming ASR.

Example (on HX370):

    python streaming_asr_poc.py \
        --model /home/chimu/voice-stream-poc/models/stream-ctc/model.int8.onnx \
        --tokens /home/chimu/voice-stream-poc/models/stream-ctc/tokens.txt \
        /tmp/sherpa203-tts-24k.wav

This PoC feeds 100 ms chunks into the online recognizer and prints every
changed partial hypothesis. It does not touch the production 6008 service.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

SAMPLE_RATE = 16000


def decode_audio(path: Path) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "f32le", "-"],
        check=True,
        stdout=subprocess.PIPE,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chunk-ms", type=int, default=100)
    parser.add_argument("--tail-silence", type=float, default=0.6)
    args = parser.parse_args()

    recognizer = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
        tokens=str(args.tokens),
        model=str(args.model),
        num_threads=args.threads,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        enable_endpoint_detection=False,
    )

    samples = decode_audio(args.audio)
    stream = recognizer.create_stream()
    chunk = int(SAMPLE_RATE * args.chunk_ms / 1000)
    started = time.time()
    last_text = ""
    first_partial_ms = None

    for offset in range(0, samples.size, chunk):
        stream.accept_waveform(SAMPLE_RATE, samples[offset : offset + chunk])
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        result = recognizer.get_result(stream)
        text = (result if isinstance(result, str) else result.text).strip()
        if text and text != last_text:
            now_ms = (time.time() - started) * 1000
            if first_partial_ms is None:
                first_partial_ms = now_ms
            print(f"partial@{now_ms:.0f}ms: {text}")
            last_text = text

    # Online CTC models need trailing silence to flush the last tokens.
    if args.tail_silence > 0:
        stream.accept_waveform(
            SAMPLE_RATE, np.zeros(int(SAMPLE_RATE * args.tail_silence), dtype=np.float32)
        )
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        tail_text = recognizer.get_result(stream)
        tail_text = tail_text if isinstance(tail_text, str) else tail_text.text
        tail_text = tail_text.strip()
        if tail_text and tail_text != last_text:
            print(f"flush@{((time.time() - started) * 1000):.0f}ms: {tail_text}")

    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    final_result = recognizer.get_result(stream)
    final_text = (final_result if isinstance(final_result, str) else final_result.text).strip()
    total_ms = (time.time() - started) * 1000

    print(f"audio_s={samples.size / SAMPLE_RATE:.2f}")
    print(f"first_partial_ms={first_partial_ms}")
    print(f"total_ms={total_ms:.0f}")
    print(f"final={final_text}")


if __name__ == "__main__":
    main()
