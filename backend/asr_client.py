"""Multi-provider streaming ASR client with X-Y cursor latency, LocalAgreement stability, and fallback."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import os
import time
import urllib.parse
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import numpy as np
import websockets

from backend.lexicon import get_keyterms
from backend.normalizer import normalize_financial_text


SAMPLE_RATE = 16000
BYTES_PER_SEC = SAMPLE_RATE * 2  # 16-bit mono PCM
SPEECH_RMS_THRESHOLD = 380.0

EventCallback = Callable[[dict], Awaitable[None]]


def compute_rms_int16(pcm_chunk: bytes) -> float:
    """Compute RMS amplitude for a 16-bit signed little-endian PCM buffer."""
    if len(pcm_chunk) < 2:
        return 0.0
    usable = len(pcm_chunk) - (len(pcm_chunk) % 2)
    samples = np.frombuffer(pcm_chunk[:usable], dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


class LocalAgreementTracker:
    """Nguyen et al. (2020) LocalAgreement-2 interim stability tracker."""

    def __init__(self) -> None:
        self._prev_words: list[str] = []
        self.hypotheses_count: int = 0
        self.revisions_count: int = 0

    def update(self, hypothesis: str) -> tuple[str, str, float]:
        """Split interim text into (confirmed_stable_prefix, speculative_tail, stability_ratio)."""
        words = hypothesis.strip().split()
        if not words:
            return "", "", 1.0

        self.hypotheses_count += 1
        lcp = 0
        limit = min(len(self._prev_words), len(words))
        while lcp < limit and self._prev_words[lcp].lower() == words[lcp].lower():
            lcp += 1

        if self._prev_words and lcp < len(self._prev_words):
            self.revisions_count += 1

        self._prev_words = words
        confirmed = " ".join(words[:lcp])
        speculative = " ".join(words[lcp:])
        stability_ratio = round(lcp / len(words), 3)
        return confirmed, speculative, stability_ratio

    def reset(self) -> None:
        self._prev_words = []
        self.hypotheses_count = 0
        self.revisions_count = 0


@dataclass(frozen=True)
class UtteranceTimingSnapshot:
    """Immutable timing snapshot captured at endpoint trigger so async decoding never races."""

    onset_ts: float | None
    eos_ts: float | None
    first_chunk_ts: float | None
    first_interim_emitted: bool
    first_interim_ms: float | None


@dataclass
class UtteranceTelemetry:
    """Tracks per-utterance timestamps and X - Y streaming cursor lag."""

    audio_bytes_sent: int = 0
    utterance_speech_onset_ts: float | None = None
    last_speech_chunk_ts: float | None = None
    first_chunk_ts: float | None = None
    first_interim_emitted: bool = False
    first_interim_ms: float | None = None
    pending_raw_segments: list[str] = field(default_factory=list)
    utterance_index: int = 0

    def note_audio_chunk(self, pcm_chunk: bytes, threshold: float = SPEECH_RMS_THRESHOLD) -> float:
        now = time.perf_counter()
        self.audio_bytes_sent += len(pcm_chunk)
        if self.first_chunk_ts is None:
            self.first_chunk_ts = now
        rms = compute_rms_int16(pcm_chunk)
        if rms >= threshold:
            if self.utterance_speech_onset_ts is None:
                self.utterance_speech_onset_ts = now
            self.last_speech_chunk_ts = now
        return rms

    @property
    def total_audio_sent_sec(self) -> float:
        return self.audio_bytes_sent / BYTES_PER_SEC

    def compute_cursor_lag_ms(self, transcript_cursor_sec: float | None) -> float | None:
        if transcript_cursor_sec is None:
            return None
        lag_sec = max(0.0, self.total_audio_sent_sec - transcript_cursor_sec)
        return round(lag_sec * 1000.0, 2)

    def record_interim_latency(self) -> float:
        if self.first_interim_emitted and self.first_interim_ms is not None:
            return self.first_interim_ms
        now = time.perf_counter()
        ref = self.utterance_speech_onset_ts or self.first_chunk_ts or now
        ms = round(max(0.0, (now - ref) * 1000.0), 2)
        self.first_interim_emitted = True
        self.first_interim_ms = ms
        return ms

    def pop_utterance_snapshot(self) -> UtteranceTimingSnapshot:
        """Capture and reset utterance timing state before dispatching async finalization."""
        snap = UtteranceTimingSnapshot(
            onset_ts=self.utterance_speech_onset_ts,
            eos_ts=self.last_speech_chunk_ts,
            first_chunk_ts=self.first_chunk_ts,
            first_interim_emitted=self.first_interim_emitted,
            first_interim_ms=self.first_interim_ms,
        )
        self.utterance_speech_onset_ts = None
        self.last_speech_chunk_ts = None
        self.first_interim_emitted = False
        self.first_interim_ms = None
        return snap

    def record_final_latency(
        self,
        snapshot: UtteranceTimingSnapshot | None = None,
    ) -> tuple[float, float]:
        """Return (interim_latency_ms, final_latency_ms) and reset per-utterance timers."""
        now = time.perf_counter()
        if snapshot is not None:
            if snapshot.first_interim_emitted and snapshot.first_interim_ms is not None:
                interim_ms = snapshot.first_interim_ms
            else:
                ref = snapshot.onset_ts or snapshot.first_chunk_ts or now
                interim_ms = round(max(0.0, (now - ref) * 1000.0), 2)
            eos_ref = snapshot.eos_ts or snapshot.onset_ts or snapshot.first_chunk_ts or now
        else:
            interim_ms = self.record_interim_latency()
            eos_ref = (
                self.last_speech_chunk_ts
                or self.utterance_speech_onset_ts
                or self.first_chunk_ts
                or now
            )
            self.utterance_speech_onset_ts = None
            self.last_speech_chunk_ts = None
            self.first_interim_emitted = False
            self.first_interim_ms = None

        final_ms = round(max(0.0, (now - eos_ref) * 1000.0), 2)
        self.utterance_index += 1
        return interim_ms, final_ms


def resolve_provider(requested: str | None = None) -> str:
    """Resolve active ASR provider based on request preference and configured credentials."""
    choice = (requested or os.getenv("ASR_PROVIDER", "auto")).strip().lower()
    has_dg = bool(os.getenv("DEEPGRAM_API_KEY", "").strip())
    has_sarvam = bool(os.getenv("SARVAM_API_KEY", "").strip())

    if choice == "deepgram":
        if not has_dg:
            raise RuntimeError("DEEPGRAM_API_KEY is not set in environment or .env")
        return "deepgram"
    if choice == "sarvam":
        if not has_sarvam:
            raise RuntimeError("SARVAM_API_KEY is not set in environment or .env")
        return "sarvam"
    if choice == "local":
        return "local"

    # auto mode
    if has_dg:
        return "deepgram"
    if has_sarvam:
        return "sarvam"
    return "local"


def build_deepgram_url(mode: str = "optimized", sector: str = "all") -> str:
    """Build Deepgram Nova-3 WebSocket URL with optional keyterm prompting."""
    model = os.getenv("DEEPGRAM_MODEL", "nova-3")
    language = os.getenv("DEEPGRAM_LANGUAGE", "en-IN")
    endpointing = os.getenv("DEEPGRAM_ENDPOINTING_MS", "300")
    utterance_end = os.getenv("DEEPGRAM_UTTERANCE_END_MS", "1000")

    params: list[tuple[str, str]] = [
        ("model", model),
        ("language", language),
        ("encoding", "linear16"),
        ("sample_rate", str(SAMPLE_RATE)),
        ("channels", "1"),
        ("interim_results", "true"),
        ("endpointing", str(endpointing)),
        ("utterance_end_ms", str(utterance_end)),
        ("smart_format", "true"),
        ("punctuate", "true"),
        ("vad_events", "true"),
    ]
    if mode == "optimized":
        for term in get_keyterms(sector):
            params.append(("keyterm", term))

    return "wss://api.deepgram.com/v1/listen?" + urllib.parse.urlencode(params)


def _ws_connect(url: str, headers: dict[str, str]):
    """Connect using websockets library handling both additional_headers and extra_headers."""
    sig = inspect.signature(websockets.connect)
    if "additional_headers" in sig.parameters:
        return websockets.connect(url, additional_headers=headers, ping_interval=20, ping_timeout=20)
    return websockets.connect(url, extra_headers=headers, ping_interval=20, ping_timeout=20)


class BaseStreamSession(ABC):
    """Unified streaming ASR session interface emitting interim, final, and telemetry events."""

    provider_name: str = "base"

    def __init__(self, mode: str, sector: str, emit: EventCallback) -> None:
        self.mode = mode  # "optimized" | "baseline"
        self.sector = sector
        self.emit = emit
        self.telemetry = UtteranceTelemetry()
        self.agreement = LocalAgreementTracker()
        self._closed = False

    @abstractmethod
    async def start(self) -> None:
        ...

    @abstractmethod
    async def send_audio(self, pcm_chunk: bytes) -> None:
        ...

    @abstractmethod
    async def update_sector(self, sector: str) -> None:
        ...

    @abstractmethod
    async def finalize(self) -> None:
        ...

    @abstractmethod
    async def close(self) -> None:
        ...

    async def _emit_interim(
        self,
        raw_text: str,
        cursor_sec: float | None = None,
        confidence: float | None = None,
    ) -> None:
        text = raw_text.strip()
        if not text:
            return
        interim_ms = self.telemetry.record_interim_latency()
        cursor_lag_ms = self.telemetry.compute_cursor_lag_ms(cursor_sec)
        confirmed, speculative, stability = self.agreement.update(text)
        await self.emit({
            "type": "interim",
            "provider": self.provider_name,
            "mode": self.mode,
            "sector": self.sector,
            "raw_text": text,
            "confirmed_text": confirmed,
            "speculative_text": speculative,
            "stability_ratio": stability,
            "interim_latency_ms": interim_ms,
            "cursor_lag_ms": cursor_lag_ms,
            "audio_sent_sec": round(self.telemetry.total_audio_sent_sec, 3),
            "transcript_cursor_sec": round(cursor_sec, 3) if cursor_sec is not None else None,
            "confidence": round(confidence, 3) if confidence is not None else None,
        })

    async def _emit_final_utterance(
        self,
        raw_text: str,
        cursor_sec: float | None = None,
        confidence: float | None = None,
        timing_snapshot: UtteranceTimingSnapshot | None = None,
        revisions_override: int | None = None,
    ) -> None:
        text = " ".join(raw_text.strip().split())
        if not text:
            return

        if self.mode == "optimized":
            norm = normalize_financial_text(text)
            final_text = norm.normalized_text
            corrections = norm.corrections
            post_ms = norm.post_process_ms
        else:
            final_text = text
            corrections = []
            post_ms = 0.0

        interim_ms, final_ms = self.telemetry.record_final_latency(snapshot=timing_snapshot)
        cursor_lag_ms = self.telemetry.compute_cursor_lag_ms(cursor_sec)
        revisions = revisions_override if revisions_override is not None else self.agreement.revisions_count
        self.agreement.reset()

        await self.emit({
            "type": "final",
            "utterance_id": self.telemetry.utterance_index,
            "provider": self.provider_name,
            "mode": self.mode,
            "sector": self.sector,
            "raw_text": text,
            "final_text": final_text,
            "corrections": corrections,
            "interim_latency_ms": interim_ms,
            "final_latency_ms": final_ms,
            "post_process_ms": post_ms,
            "cursor_lag_ms": cursor_lag_ms,
            "confidence": round(confidence, 3) if confidence is not None else None,
            "revisions_count": revisions,
        })


class DeepgramStreamSession(BaseStreamSession):
    """Real-time Deepgram Nova-3 WebSocket client with keyterm prompting & mid-stream Configure."""

    provider_name = "deepgram"

    def __init__(self, mode: str, sector: str, emit: EventCallback) -> None:
        super().__init__(mode, sector, emit)
        self._api_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._keepalive_task: asyncio.Task | None = None
        self._done_event = asyncio.Event()
        self._finalize_event = asyncio.Event()

    async def start(self) -> None:
        url = build_deepgram_url(self.mode, self.sector)
        headers = {"Authorization": f"Token {self._api_key}"}
        self._ws = await _ws_connect(url, headers)
        self._recv_task = asyncio.create_task(self._receive_loop())
        self._keepalive_task = asyncio.create_task(self._keepalive_loop())
        await self.emit({
            "type": "status",
            "provider": self.provider_name,
            "mode": self.mode,
            "sector": self.sector,
            "keyterm_count": len(get_keyterms(self.sector)) if self.mode == "optimized" else 0,
            "message": f"Connected to Deepgram Nova-3 ({self.mode} mode)",
        })

    async def send_audio(self, pcm_chunk: bytes) -> None:
        if self._closed or self._ws is None:
            return
        self.telemetry.note_audio_chunk(pcm_chunk)
        await self._ws.send(pcm_chunk)

    async def update_sector(self, sector: str) -> None:
        self.sector = sector
        if self._closed or self._ws is None:
            return
        keyterms = get_keyterms(sector) if self.mode == "optimized" else []
        await self._ws.send(json.dumps({"type": "Configure", "keyterms": keyterms}))
        await self.emit({
            "type": "status",
            "provider": self.provider_name,
            "mode": self.mode,
            "sector": self.sector,
            "keyterm_count": len(keyterms),
            "message": f"Swapped live keyterms -> {sector} ({len(keyterms)} terms)",
        })

    async def finalize(self) -> None:
        if self._ws is not None and not self._closed:
            self._finalize_event.clear()
            await self._ws.send(json.dumps({"type": "Finalize"}))
            try:
                await asyncio.wait_for(self._finalize_event.wait(), timeout=0.6)
            except asyncio.TimeoutError:
                if self.telemetry.pending_raw_segments:
                    full_raw = " ".join(self.telemetry.pending_raw_segments)
                    self.telemetry.pending_raw_segments.clear()
                    await self._emit_final_utterance(full_raw)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._keepalive_task:
            self._keepalive_task.cancel()
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "CloseStream"}))
                await asyncio.wait_for(self._done_event.wait(), timeout=2.5)
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
        if self._recv_task:
            self._recv_task.cancel()

    async def _keepalive_loop(self) -> None:
        try:
            while not self._closed:
                await asyncio.sleep(4.0)
                if self._ws is not None and not self._closed:
                    await self._ws.send(json.dumps({"type": "KeepAlive"}))
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _receive_loop(self) -> None:
        try:
            async for raw_msg in self._ws:
                if isinstance(raw_msg, bytes):
                    continue
                data = json.loads(raw_msg)
                msg_type = data.get("type")

                if msg_type == "Results":
                    alts = data.get("channel", {}).get("alternatives", [])
                    transcript = (alts[0].get("transcript", "") if alts else "").strip()
                    confidence = alts[0].get("confidence") if alts else None
                    start = float(data.get("start", 0.0))
                    duration = float(data.get("duration", 0.0))
                    cursor_sec = start + duration
                    is_final = bool(data.get("is_final", False))
                    speech_final = bool(data.get("speech_final", False))
                    from_finalize = bool(data.get("from_finalize", False))

                    if not is_final:
                        if transcript:
                            prefix = " ".join(self.telemetry.pending_raw_segments)
                            combined = f"{prefix} {transcript}".strip()
                            await self._emit_interim(combined, cursor_sec=cursor_sec, confidence=confidence)
                    else:
                        if transcript:
                            self.telemetry.pending_raw_segments.append(transcript)
                        if (speech_final or from_finalize) and self.telemetry.pending_raw_segments:
                            full_raw = " ".join(self.telemetry.pending_raw_segments)
                            self.telemetry.pending_raw_segments.clear()
                            await self._emit_final_utterance(full_raw, cursor_sec=cursor_sec, confidence=confidence)
                            self._finalize_event.set()
                        elif from_finalize:
                            self._finalize_event.set()
                        elif self.telemetry.pending_raw_segments:
                            # Interim view shows committed words while waiting for endpoint pause
                            await self._emit_interim(
                                " ".join(self.telemetry.pending_raw_segments),
                                cursor_sec=cursor_sec,
                                confidence=confidence,
                            )

                elif msg_type == "UtteranceEnd":
                    if self.telemetry.pending_raw_segments:
                        full_raw = " ".join(self.telemetry.pending_raw_segments)
                        self.telemetry.pending_raw_segments.clear()
                        cursor_sec = data.get("last_word_end")
                        await self._emit_final_utterance(
                            full_raw,
                            cursor_sec=float(cursor_sec) if cursor_sec is not None else None,
                        )

                elif msg_type == "Metadata":
                    if self.telemetry.pending_raw_segments:
                        full_raw = " ".join(self.telemetry.pending_raw_segments)
                        self.telemetry.pending_raw_segments.clear()
                        await self._emit_final_utterance(full_raw)
                    self._done_event.set()
                    self._finalize_event.set()

                elif msg_type == "ConfigureFailure":
                    await self.emit({
                        "type": "warning",
                        "message": f"Deepgram ConfigureFailure: {data.get('description', data)}",
                    })

        except asyncio.CancelledError:
            pass
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as exc:
            await self.emit({"type": "error", "message": f"Deepgram error: {exc}"})
        finally:
            if self.telemetry.pending_raw_segments:
                full_raw = " ".join(self.telemetry.pending_raw_segments)
                self.telemetry.pending_raw_segments.clear()
                await self._emit_final_utterance(full_raw)
            self._done_event.set()
            self._finalize_event.set()


def build_sarvam_url() -> str:
    """Build Sarvam AI Realtime Streaming WebSocket URL for 16 kHz PCM16."""
    model = os.getenv("SARVAM_MODEL", "saaras:v4")
    lang = os.getenv("SARVAM_LANGUAGE", "en-IN")
    params = urllib.parse.urlencode([
        ("model", model),
        ("language_code", lang),
        ("mode", "transcribe"),
        ("input_audio_codec", "pcm_s16le"),
        ("sample_rate", str(SAMPLE_RATE)),
        ("flush_signal", "true"),
    ])
    return f"wss://api.sarvam.ai/speech-to-text-realtime/ws?{params}"


class SarvamStreamSession(BaseStreamSession):
    """Sarvam AI Saaras realtime WebSocket client (alternative Indian-English provider)."""

    provider_name = "sarvam"

    def __init__(self, mode: str, sector: str, emit: EventCallback) -> None:
        super().__init__(mode, sector, emit)
        self._api_key = os.getenv("SARVAM_API_KEY", "").strip()
        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._done_event = asyncio.Event()
        self._final_event = asyncio.Event()

    async def start(self) -> None:
        model = os.getenv("SARVAM_MODEL", "saaras:v4")
        url = build_sarvam_url()
        self._ws = await _ws_connect(url, {"Api-Subscription-Key": self._api_key})
        self._recv_task = asyncio.create_task(self._receive_loop())
        await self.emit({
            "type": "status",
            "provider": self.provider_name,
            "mode": self.mode,
            "sector": self.sector,
            "keyterm_count": len(get_keyterms(self.sector)) if self.mode == "optimized" else 0,
            "message": f"Connected to Sarvam {model} realtime ({self.mode} mode)",
        })

    async def send_audio(self, pcm_chunk: bytes) -> None:
        if self._closed or self._ws is None:
            return
        self.telemetry.note_audio_chunk(pcm_chunk)
        payload = {
            "event": "audio_input",
            "audio": base64.b64encode(pcm_chunk).decode("ascii"),
        }
        await self._ws.send(json.dumps(payload))

    async def update_sector(self, sector: str) -> None:
        self.sector = sector
        await self.emit({
            "type": "status",
            "provider": self.provider_name,
            "mode": self.mode,
            "sector": self.sector,
            "message": f"Updated post-processing context profile -> {sector}",
        })

    async def finalize(self) -> None:
        if self._ws is not None and not self._closed:
            self._final_event.clear()
            await self._ws.send(json.dumps({"event": "flush"}))
            try:
                await asyncio.wait_for(self._final_event.wait(), timeout=0.8)
            except asyncio.TimeoutError:
                pass

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"event": "flush"}))
                await asyncio.wait_for(self._final_event.wait(), timeout=1.0)
            except Exception:
                pass
            try:
                await self._ws.send(json.dumps({"event": "end"}))
                await asyncio.wait_for(self._done_event.wait(), timeout=1.5)
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
        if self._recv_task:
            self._recv_task.cancel()

    async def _receive_loop(self) -> None:
        try:
            async for raw_msg in self._ws:
                if isinstance(raw_msg, bytes):
                    continue
                data = json.loads(raw_msg)
                event_type = data.get("event") or data.get("type")
                if event_type == "error":
                    await self.emit({
                        "type": "error",
                        "message": f"Sarvam error: {data.get('message', data)}",
                    })
                    continue

                transcript = (
                    data.get("transcript")
                    or data.get("data", {}).get("transcript")
                    or ""
                ).strip()
                if not transcript:
                    continue

                if event_type in {"transcript.final", "data"} or data.get("is_final"):
                    await self._emit_final_utterance(transcript)
                    self._final_event.set()
                elif event_type in {"transcript.partial", "partial"}:
                    await self._emit_interim(transcript)
        except asyncio.CancelledError:
            pass
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as exc:
            await self.emit({"type": "error", "message": f"Sarvam error: {exc}"})
        finally:
            self._final_event.set()
            self._done_event.set()


# Shared singleton faster-whisper model cache so startup/session switch has zero reload penalty.
_WHISPER_MODELS: dict[str, object] = {}


def get_local_whisper_model():
    """Load, warm up, and cache faster-whisper CPU model for zero-key fallback."""
    from faster_whisper import WhisperModel

    model_name = os.getenv("LOCAL_WHISPER_MODEL", "tiny.en")
    compute_type = os.getenv("LOCAL_WHISPER_COMPUTE_TYPE", "int8")
    key = f"{model_name}:{compute_type}"
    if key not in _WHISPER_MODELS:
        cpu_threads = min(8, os.cpu_count() or 4)
        model = WhisperModel(
            model_name,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        # Single warmup pass avoids first-utterance CTranslate2 JIT latency spikes.
        warmup_audio = np.zeros(int(SAMPLE_RATE * 0.4), dtype=np.float32)
        segs, _ = model.transcribe(
            warmup_audio,
            language="en",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            vad_filter=False,
            without_timestamps=True,
        )
        for _ in segs:
            pass
        _WHISPER_MODELS[key] = model
    return _WHISPER_MODELS[key]


class LocalWhisperStreamSession(BaseStreamSession):
    """Zero-key local streaming ASR using faster-whisper + adaptive RMS VAD endpointing."""

    provider_name = "local"

    def __init__(self, mode: str, sector: str, emit: EventCallback) -> None:
        super().__init__(mode, sector, emit)
        self._model = None
        self._speech_buf = bytearray()
        self._preroll: deque[bytes] = deque(maxlen=3)
        self._in_speech = False
        self._silence_chunks = 0
        self._active_speech_chunks = 0
        self._noise_floor = 120.0
        self._last_interim_ts = 0.0
        self._interim_busy = False
        self._pending_finals = 0
        self._endpoint_chunks = max(4, int(int(os.getenv("LOCAL_ENDPOINTING_MS", "450")) / 50))
        self._decode_lock = asyncio.Lock()
        self._interim_tasks: set[asyncio.Task] = set()
        self._final_tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self._model = await loop.run_in_executor(None, get_local_whisper_model)
        model_name = os.getenv("LOCAL_WHISPER_MODEL", "tiny.en")
        keyterm_count = len(get_keyterms(self.sector)) if self.mode == "optimized" else 0
        await self.emit({
            "type": "status",
            "provider": self.provider_name,
            "mode": self.mode,
            "sector": self.sector,
            "keyterm_count": keyterm_count,
            "message": f"Ready on local faster-whisper ({model_name}, {self.mode} mode)",
        })

    def _adaptive_threshold(self) -> float:
        return min(1400.0, max(SPEECH_RMS_THRESHOLD, self._noise_floor * 2.4))

    def _build_initial_prompt(self) -> str | None:
        if self.mode != "optimized":
            return None
        sector_prompts = {
            "banking_nbfc": "Indian banking earnings call: HDFC Bank, ICICI Bank, Bajaj Finserv, GNPA, NNPA, NIM, CASA, AUM, ARPU, SEBI, RBI, NBFC, P/E, Q3, FY26, crore, YoY.",
            "it_tech": "Indian IT earnings call: TCS, Infosys, KPIT Technologies, Dixon Tech, ROCE, EV/EBITDA, CAGR, CAPEX, P/E, bps, YoY, QoQ, crore.",
            "consumer_auto": "Indian equities earnings call: EBITDA, CAPEX, OPEX, Dixon Tech, Trent, M&M, L&T, Nifty 50, Sensex, FII, DII, bps, QoQ, FY27, crore.",
        }
        return sector_prompts.get(
            self.sector,
            "Indian equity earnings call: HDFC Bank, Bajaj Finserv, TCS, Infosys, KPIT Technologies, Dixon Tech, Trent, L&T, M&M, Nifty 50, EBITDA, PAT, NIM, GNPA, NNPA, CASA, ROCE, EV/EBITDA, P/E, CAGR, ARPU, AUM, CAPEX, SEBI, RBI, NBFC, bps, YoY, QoQ, crore.",
        )

    def _transcribe_sync(self, pcm_bytes: bytes, beam_size: int) -> str:
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable < 2560:  # < 80ms audio
            return ""
        audio = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self._model.transcribe(
            audio,
            language="en",
            beam_size=beam_size,
            best_of=1,
            temperature=0.0,
            vad_filter=False,
            without_timestamps=True,
            condition_on_previous_text=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            initial_prompt=self._build_initial_prompt(),
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

    async def _run_interim(self, snapshot: bytes, audio_sec: float) -> None:
        if self._interim_busy or self._closed or self._pending_finals > 0 or self._decode_lock.locked():
            return
        self._interim_busy = True
        try:
            async with self._decode_lock:
                if self._pending_finals > 0 or self._closed:
                    return
                loop = asyncio.get_running_loop()
                text = await loop.run_in_executor(None, self._transcribe_sync, snapshot, 1)
            if text and not self._closed and self._pending_finals == 0:
                await self._emit_interim(text, cursor_sec=audio_sec)
        finally:
            self._interim_busy = False

    async def _finalize_snapshot(
        self,
        snapshot_pcm: bytes,
        audio_sec: float,
        timing_snap: UtteranceTimingSnapshot,
        revisions: int,
    ) -> None:
        try:
            async with self._decode_lock:
                loop = asyncio.get_running_loop()
                text = await loop.run_in_executor(None, self._transcribe_sync, snapshot_pcm, 1)
            if text:
                await self._emit_final_utterance(
                    text,
                    cursor_sec=audio_sec,
                    timing_snapshot=timing_snap,
                    revisions_override=revisions,
                )
        finally:
            self._pending_finals = max(0, self._pending_finals - 1)

    def _dispatch_flush(self) -> None:
        if not self._speech_buf:
            return
        snapshot_pcm = bytes(self._speech_buf)
        self._speech_buf.clear()
        self._preroll.clear()
        self._in_speech = False
        self._silence_chunks = 0
        self._active_speech_chunks = 0
        audio_sec = self.telemetry.total_audio_sent_sec
        timing_snap = self.telemetry.pop_utterance_snapshot()
        revisions = self.agreement.revisions_count
        self.agreement.reset()

        self._pending_finals += 1
        task = asyncio.create_task(
            self._finalize_snapshot(snapshot_pcm, audio_sec, timing_snap, revisions)
        )
        self._final_tasks.append(task)
        task.add_done_callback(lambda t: self._final_tasks.remove(t) if t in self._final_tasks else None)

    async def send_audio(self, pcm_chunk: bytes) -> None:
        if self._closed or not pcm_chunk:
            return
        threshold = self._adaptive_threshold()
        rms = self.telemetry.note_audio_chunk(pcm_chunk, threshold=threshold)
        is_speech = rms >= threshold

        if is_speech:
            if not self._in_speech and self._preroll:
                self._speech_buf.extend(b"".join(self._preroll))
                self._preroll.clear()
            self._in_speech = True
            self._silence_chunks = 0
            self._active_speech_chunks += 1
            self._speech_buf.extend(pcm_chunk)
        elif self._in_speech:
            self._speech_buf.extend(pcm_chunk)
            self._silence_chunks += 1
            if self._silence_chunks >= self._endpoint_chunks and len(self._speech_buf) >= 9600:
                self._dispatch_flush()
                return
        else:
            self._preroll.append(pcm_chunk)
            if rms < threshold * 0.85:
                self._noise_floor = (0.9 * self._noise_floor) + (0.1 * rms)

        # Prevent unbounded buffering on long continuous speech (>28s Whisper context)
        if len(self._speech_buf) >= 28 * BYTES_PER_SEC:
            self._dispatch_flush()
            return

        now = time.perf_counter()
        # Trigger interim inference during active speech once >=200 ms of speech has been observed
        if (
            self._in_speech
            and self._silence_chunks == 0
            and not self._interim_busy
            and self._pending_finals == 0
            and self._active_speech_chunks >= 4
            and (now - self._last_interim_ts) >= 0.50
        ):
            self._last_interim_ts = now
            max_window = 4 * BYTES_PER_SEC
            snapshot = bytes(self._speech_buf[-max_window:])
            audio_sec = self.telemetry.total_audio_sent_sec
            task = asyncio.create_task(self._run_interim(snapshot, audio_sec))
            self._interim_tasks.add(task)
            task.add_done_callback(self._interim_tasks.discard)

    async def update_sector(self, sector: str) -> None:
        self.sector = sector
        count = len(get_keyterms(sector)) if self.mode == "optimized" else 0
        await self.emit({
            "type": "status",
            "provider": self.provider_name,
            "mode": self.mode,
            "sector": self.sector,
            "keyterm_count": count,
            "message": f"Updated local ASR prompt profile -> {sector} ({count} terms)",
        })

    async def finalize(self) -> None:
        if self._interim_tasks:
            await asyncio.gather(*list(self._interim_tasks), return_exceptions=True)
        self._dispatch_flush()
        while self._final_tasks:
            pending = list(self._final_tasks)
            await asyncio.gather(*pending, return_exceptions=True)

    async def close(self) -> None:
        if self._closed:
            return
        await self.finalize()
        self._closed = True


def create_asr_session(
    provider: str | None,
    mode: str,
    sector: str,
    emit: EventCallback,
) -> BaseStreamSession:
    """Factory returning the configured streaming ASR session."""
    resolved = resolve_provider(provider)
    if resolved == "deepgram":
        return DeepgramStreamSession(mode=mode, sector=sector, emit=emit)
    if resolved == "sarvam":
        return SarvamStreamSession(mode=mode, sector=sector, emit=emit)
    return LocalWhisperStreamSession(mode=mode, sector=sector, emit=emit)
