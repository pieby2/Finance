"""Real-time audio replay utilities supporting .wav and .mp3 files at 16 kHz mono PCM16."""

from __future__ import annotations

import asyncio
import time
import wave
from pathlib import Path
from typing import AsyncIterator

import av
import numpy as np


TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2  # 16-bit signed PCM


def decode_to_pcm16_16khz(audio_path: str | Path) -> bytes:
    """Decode any .wav/.mp3/.m4a/.flac file into 16 kHz mono 16-bit signed PCM bytes."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # Fast zero-overhead path for canonical 16 kHz mono 16-bit PCM WAV files
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                if (
                    wf.getframerate() == TARGET_SAMPLE_RATE
                    and wf.getnchannels() == TARGET_CHANNELS
                    and wf.getsampwidth() == SAMPLE_WIDTH_BYTES
                ):
                    return wf.readframes(wf.getnframes())
        except wave.Error:
            pass

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=TARGET_SAMPLE_RATE,
    )
    chunks: list[bytes] = []
    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in {path}")
        stream = audio_streams[0]
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(np.asarray(arr, dtype=np.int16).tobytes())
        for flushed in resampler.resample(None):
            arr = flushed.to_ndarray()
            chunks.append(np.asarray(arr, dtype=np.int16).tobytes())

    return b"".join(chunks)


def get_audio_duration_sec(audio_path: str | Path) -> float:
    """Return exact duration in seconds at 16 kHz mono PCM16."""
    pcm = decode_to_pcm16_16khz(audio_path)
    return len(pcm) / (TARGET_SAMPLE_RATE * SAMPLE_WIDTH_BYTES)


async def stream_audio_realtime(
    audio_path: str | Path,
    chunk_ms: int = 50,
    trailing_silence_ms: int = 450,
) -> AsyncIterator[bytes]:
    """Yield 50 ms 16 kHz mono PCM16 chunks paced accurately against wall-clock time."""
    pcm = decode_to_pcm16_16khz(audio_path)
    if trailing_silence_ms > 0:
        silence_bytes = int(TARGET_SAMPLE_RATE * (trailing_silence_ms / 1000.0)) * SAMPLE_WIDTH_BYTES
        pcm = pcm + (b"\x00" * silence_bytes)

    bytes_per_chunk = int(TARGET_SAMPLE_RATE * (chunk_ms / 1000.0)) * SAMPLE_WIDTH_BYTES
    chunk_sec = chunk_ms / 1000.0
    start_time = time.perf_counter()

    offset = 0
    chunk_idx = 0
    while offset < len(pcm):
        chunk = pcm[offset : offset + bytes_per_chunk]
        offset += bytes_per_chunk
        yield chunk
        chunk_idx += 1
        target_ts = start_time + (chunk_idx * chunk_sec)
        sleep_for = target_ts - time.perf_counter()
        if sleep_for > 0:
            await asyncio.sleep(sleep_for)
        else:
            # Yield event loop control even when slightly behind OS timer granularity
            await asyncio.sleep(0)
