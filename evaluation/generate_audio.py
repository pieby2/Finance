"""Generate 16 kHz mono PCM16 WAV evaluation clips using Indian-English neural voices."""

from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path

import av
import edge_tts
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def _mp3_to_wav_16khz_mono(mp3_path: Path, wav_path: Path) -> None:
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks: list[bytes] = []
    with av.open(str(mp3_path)) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                chunks.append(np.asarray(out_frame.to_ndarray(), dtype=np.int16).tobytes())
        for flushed in resampler.resample(None):
            chunks.append(np.asarray(flushed.to_ndarray(), dtype=np.int16).tobytes())

    pcm = b"".join(chunks)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm)


async def synthesize_clip(text: str, voice: str, wav_path: Path) -> None:
    mp3_path = wav_path.with_suffix(".tmp.mp3")
    communicate = edge_tts.Communicate(text, voice=voice, rate="+0%")
    await communicate.save(str(mp3_path))
    _mp3_to_wav_16khz_mono(mp3_path, wav_path)
    mp3_path.unlink(missing_ok=True)


async def main() -> None:
    items = json.loads((BASE_DIR / "test_sentences.json").read_text(encoding="utf-8"))
    for item in items:
        wav_path = AUDIO_DIR / item["audio_file"]
        print(f"Synthesizing {item['id']} ({item['voice']}) -> {wav_path.name}")
        await synthesize_clip(item["tts_text"], item["voice"], wav_path)

    # Also generate a non-financial negative control clip for over-correction verification
    neg_wav = AUDIO_DIR / "neg_01_coffee.wav"
    print(f"Synthesizing negative control -> {neg_wav.name}")
    await synthesize_clip(
        "I had a bit of coffee before the call.",
        "en-IN-PrabhatNeural",
        neg_wav,
    )
    print("Audio generation complete.")


if __name__ == "__main__":
    asyncio.run(main())
