"""Tests for streaming ASR helpers, WAV resampling, and FastAPI/WebSocket endpoints."""

from __future__ import annotations

import io
import struct
import time
import urllib.parse
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from backend.asr_client import (
    LocalAgreementTracker,
    UtteranceTelemetry,
    build_deepgram_url,
    build_sarvam_url,
)
from backend.lexicon import get_keyterms
from backend.main import app
from backend.replay import decode_to_pcm16_16khz


def test_deepgram_url_baseline_vs_optimized():
    baseline_url = build_deepgram_url(mode="baseline", sector="all")
    opt_url = build_deepgram_url(mode="optimized", sector="banking_nbfc")

    b_params = urllib.parse.parse_qs(urllib.parse.urlparse(baseline_url).query)
    o_params = urllib.parse.parse_qs(urllib.parse.urlparse(opt_url).query)

    assert b_params["model"] == ["nova-3"]
    assert b_params["language"] == ["en-IN"]
    assert "keyterm" not in b_params
    assert len(o_params.get("keyterm", [])) > 15
    assert "HDFC Bank" in o_params["keyterm"]
    assert "GNPA" in o_params["keyterm"]


def test_keyterm_token_budget_under_500():
    for sector in ("all", "banking_nbfc", "it_tech", "consumer_auto"):
        terms = get_keyterms(sector)
        approx_tokens = sum(max(1, len(t.replace("/", " ").replace("&", " ").split())) for t in terms)
        assert approx_tokens < 480
    assert "P/E" in get_keyterms("all")


def test_sarvam_realtime_url_format():
    url = build_sarvam_url()
    parsed = urllib.parse.urlparse(url)
    params = urllib.parse.parse_qs(parsed.query)
    assert parsed.path == "/speech-to-text-realtime/ws"
    assert params["input_audio_codec"] == ["pcm_s16le"]
    assert params["sample_rate"] == ["16000"]
    assert params["flush_signal"] == ["true"]


def test_utterance_telemetry_ignores_leading_silence():
    t = UtteranceTelemetry()
    silent_chunk = b"\x00\x00" * 800
    for _ in range(5):
        t.note_audio_chunk(silent_chunk)
    assert t.utterance_speech_onset_ts is None

    time.sleep(0.06)
    loud_chunk = struct.pack("<800h", *([2000] * 800))
    t.note_audio_chunk(loud_chunk)
    assert t.utterance_speech_onset_ts is not None
    interim_ms = t.record_interim_latency()
    assert interim_ms < 50.0


def test_local_agreement_tracker():
    tracker = LocalAgreementTracker()
    c1, s1, _ = tracker.update("HDFC Bank")
    assert c1 == ""
    assert s1 == "HDFC Bank"

    c2, s2, ratio2 = tracker.update("HDFC Bank reported Q3")
    assert c2 == "HDFC Bank"
    assert s2 == "reported Q3"
    assert ratio2 == 0.5

    c3, s3, ratio3 = tracker.update("HDFC Bank reported Q3 FY26")
    assert c3 == "HDFC Bank reported Q3"
    assert s3 == "FY26"
    assert ratio3 == 0.8

    tracker.update("HDFC Bank revised")
    assert tracker.revisions_count == 1
    tracker.reset()
    assert tracker.revisions_count == 0
    assert tracker.hypotheses_count == 0


def test_replay_decode_wav(tmp_path: Path):
    sample_wav = Path(__file__).resolve().parent.parent / "evaluation" / "audio" / "sent_01_hdfc.wav"
    if sample_wav.exists():
        pcm = decode_to_pcm16_16khz(sample_wav)
        assert len(pcm) > 32000  # > 1 second of 16kHz 16-bit mono PCM
        assert len(pcm) % 2 == 0

    # Verify arbitrary 44.1 kHz stereo WAV is resampled cleanly to 16 kHz mono PCM16
    stereo_wav = tmp_path / "stereo_44k.wav"
    with wave.open(str(stereo_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00" * (44100 * 2))  # 1.0 sec stereo
    resampled = decode_to_pcm16_16khz(stereo_wav)
    # Expect ~16,000 samples * 2 bytes = 32,000 bytes (allow small frame-boundary tolerance)
    assert 31000 <= len(resampled) <= 33000


def test_fastapi_http_endpoints():
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    s = client.get("/api/samples")
    assert s.status_code == 200
    assert len(s.json()["samples"]) >= 8

    k = client.get("/api/keyterms?sector=it_tech")
    assert k.status_code == 200
    assert "KPIT Technologies" in k.json()["terms"]

    n = client.post(
        "/api/normalize",
        json={"text": "a bit of margin rose 45 bips why oh why to 1250 crow as gmpa fell"},
    )
    assert n.status_code == 200
    body = n.json()
    assert body["normalized_text"] == "EBITDA margin rose 45 bps YoY to ₹1,250 crore as GNPA fell"
    assert body["post_process_ms"] < 100.0

    audio_resp = client.get("/api/audio/sent_01")
    assert audio_resp.status_code == 200
    assert audio_resp.headers["content-type"] == "audio/wav"

    neg_resp = client.get("/api/audio/neg_01_coffee")
    assert neg_resp.status_code == 200

    # Test audio upload endpoint with a small valid 16kHz mono WAV buffer
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    buf.seek(0)
    up_resp = client.post("/api/upload-audio", files={"file": ("probe.wav", buf.getvalue(), "audio/wav")})
    assert up_resp.status_code == 200
    assert up_resp.json()["duration_sec"] == 0.1
    # Clean up uploaded probe file
    uploaded_file = Path(__file__).resolve().parent.parent / "uploads" / up_resp.json()["file_id"]
    uploaded_file.unlink(missing_ok=True)


def test_websocket_transcribe_lifecycle():
    client = TestClient(app)
    with client.websocket_connect("/ws/transcribe?mode=optimized&sector=all&provider=local") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "status"
        assert ready["provider"] == "local"

        ws.send_json({"type": "set_sector", "sector": "banking_nbfc"})
        swapped = ws.receive_json()
        assert swapped["type"] == "status"
        assert swapped["sector"] == "banking_nbfc"

        ws.send_json({"type": "stop"})
