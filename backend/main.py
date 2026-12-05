"""FastAPI backend serving the live UI, WebSocket streaming ASR, and real-time audio replay."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.asr_client import create_asr_session, resolve_provider
from backend.lexicon import SECTOR_LABELS, get_keyterms
from backend.normalizer import normalize_financial_text
from backend.replay import get_audio_duration_sec, stream_audio_realtime


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

FRONTEND_DIR = BASE_DIR / "frontend"
EVAL_DIR = BASE_DIR / "evaluation"
AUDIO_DIR = EVAL_DIR / "audio"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="InvestKode Financial Voice ASR", version="1.0.0")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _load_sample_catalog() -> list[dict]:
    test_file = EVAL_DIR / "test_sentences.json"
    if not test_file.exists():
        return []
    data = json.loads(test_file.read_text(encoding="utf-8"))
    samples: list[dict] = []
    for item in data:
        wav_path = AUDIO_DIR / item["audio_file"]
        samples.append({
            "id": item["id"],
            "audio_file": item["audio_file"],
            "text": item["text"],
            "available": wav_path.exists(),
        })
    neg_wav = AUDIO_DIR / "neg_01_coffee.wav"
    if neg_wav.exists():
        samples.append({
            "id": "neg_01_coffee",
            "audio_file": "neg_01_coffee.wav",
            "text": "I had a bit of coffee before the call. (Negative control)",
            "available": True,
        })
    return samples


@app.get("/")
async def serve_ui():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
async def health():
    active = resolve_provider("auto")
    return {
        "status": "ok",
        "default_provider": active,
        "providers": {
            "deepgram": bool(os.getenv("DEEPGRAM_API_KEY", "").strip()),
            "sarvam": bool(os.getenv("SARVAM_API_KEY", "").strip()),
            "local": True,
        },
        "sectors": SECTOR_LABELS,
    }


@app.get("/api/samples")
async def list_samples():
    return {"samples": _load_sample_catalog()}


@app.get("/api/audio/{sample_id}")
async def get_sample_audio(sample_id: str):
    for item in _load_sample_catalog():
        if item["id"] == sample_id and item["available"]:
            return FileResponse(AUDIO_DIR / item["audio_file"], media_type="audio/wav")
    raise HTTPException(status_code=404, detail="Sample audio not found.")


@app.get("/api/keyterms")
async def list_keyterms(sector: str = Query("all")):
    terms = get_keyterms(sector)
    return {"sector": sector, "count": len(terms), "terms": terms}


@app.post("/api/normalize")
async def normalize_endpoint(payload: dict):
    text = str(payload.get("text", ""))
    res = normalize_financial_text(text)
    return {
        "raw_text": res.raw_text,
        "normalized_text": res.normalized_text,
        "corrections": res.corrections,
        "post_process_ms": res.post_process_ms,
    }


@app.post("/api/upload-audio")
async def upload_audio(file: UploadFile = File(...)):
    suffix = Path(file.filename or "audio.wav").suffix.lower()
    if suffix not in {".wav", ".mp3", ".m4a", ".ogg", ".flac"}:
        raise HTTPException(status_code=400, detail="Unsupported audio format. Use .wav or .mp3.")
    file_id = f"{uuid.uuid4().hex}{suffix}"
    dest = UPLOAD_DIR / file_id
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    # Prune uploaded clips older than 1 hour to prevent unbounded local disk growth
    cutoff = time.time() - 3600
    for existing in UPLOAD_DIR.iterdir():
        if existing.is_file() and existing.stat().st_mtime < cutoff:
            existing.unlink(missing_ok=True)
    dest.write_bytes(content)
    try:
        duration_sec = round(get_audio_duration_sec(dest), 2)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Could not decode audio file: {exc}") from exc

    return {
        "file_id": file_id,
        "filename": file.filename,
        "duration_sec": duration_sec,
    }


@app.websocket("/ws/transcribe")
async def ws_transcribe(
    websocket: WebSocket,
    mode: str = Query("optimized"),
    sector: str = Query("all"),
    provider: str = Query("auto"),
):
    await websocket.accept()
    mode = mode if mode in {"optimized", "baseline"} else "optimized"
    send_lock = asyncio.Lock()

    async def emit(event: dict) -> None:
        async with send_lock:
            await websocket.send_text(json.dumps(event))

    try:
        session = create_asr_session(provider=provider, mode=mode, sector=sector, emit=emit)
        await session.start()
    except Exception as exc:
        await emit({"type": "error", "message": str(exc)})
        await websocket.close()
        return

    replay_task: asyncio.Task | None = None

    async def _run_replay(audio_path: Path, label: str) -> None:
        try:
            duration_sec = round(get_audio_duration_sec(audio_path), 2)
            await emit({
                "type": "replay_started",
                "label": label,
                "duration_sec": duration_sec,
            })
            sent_bytes = 0
            async for chunk in stream_audio_realtime(audio_path, chunk_ms=50):
                await session.send_audio(chunk)
                sent_bytes += len(chunk)
                await emit({
                    "type": "replay_progress",
                    "audio_sent_sec": round(sent_bytes / 32000.0, 2),
                    "duration_sec": duration_sec,
                })
            await session.finalize()
            await emit({"type": "replay_finished", "label": label})
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            await emit({"type": "error", "message": f"Replay failed: {exc}"})

    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("bytes") is not None:
                await session.send_audio(msg["bytes"])
                continue

            if msg.get("text") is not None:
                try:
                    cmd = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue

                action = cmd.get("type")
                if action == "set_sector":
                    new_sector = str(cmd.get("sector", "all"))
                    await session.update_sector(new_sector)
                elif action == "finalize":
                    await session.finalize()
                elif action == "start_replay":
                    if replay_task and not replay_task.done():
                        replay_task.cancel()
                    sample_id = cmd.get("sample_id")
                    file_id = cmd.get("file_id")
                    target_path: Path | None = None
                    label = ""
                    if sample_id:
                        for item in _load_sample_catalog():
                            if item["id"] == sample_id:
                                candidate = AUDIO_DIR / item["audio_file"]
                                if candidate.exists():
                                    target_path = candidate
                                    label = item["audio_file"]
                                break
                    elif file_id:
                        candidate = (UPLOAD_DIR / Path(str(file_id)).name).resolve()
                        if candidate.parent == UPLOAD_DIR.resolve() and candidate.exists():
                            target_path = candidate
                            label = candidate.name

                    if target_path is None:
                        await emit({"type": "error", "message": "Requested audio sample or file not found."})
                    else:
                        replay_task = asyncio.create_task(_run_replay(target_path, label))
                elif action == "stop":
                    if replay_task and not replay_task.done():
                        replay_task.cancel()
                    await session.finalize()
                    break

    except WebSocketDisconnect:
        pass
    finally:
        if replay_task and not replay_task.done():
            replay_task.cancel()
        await session.close()
