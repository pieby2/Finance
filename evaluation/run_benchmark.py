"""Reproducible Baseline vs. Optimized streaming benchmark on all 8 evaluation sentences."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
from pathlib import Path

from dotenv import load_dotenv
import jiwer

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.asr_client import create_asr_session, resolve_provider
from backend.replay import stream_audio_realtime


load_dotenv(BASE_DIR / ".env")
EVAL_DIR = BASE_DIR / "evaluation"
AUDIO_DIR = EVAL_DIR / "audio"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def compute_fta(hypothesis: str, expected_terms: list[str]) -> tuple[int, int, list[str]]:
    """Compute exact Financial Term Accuracy recall on expected financial terms."""
    hits = 0
    missing: list[str] = []
    for term in expected_terms:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])")
        if pat.search(hypothesis):
            hits += 1
        else:
            missing.append(term)
    return hits, len(expected_terms), missing


def normalize_for_wer(text: str) -> str:
    """Clean trailing sentence punctuation while preserving internal financial symbols (₹, %, /, &, commas)."""
    tokens = []
    for tok in text.strip().split():
        cleaned = tok.rstrip(".;:!?")
        if cleaned.endswith(",") and not re.search(r"\d,\d", cleaned):
            cleaned = cleaned.rstrip(",")
        if cleaned:
            tokens.append(cleaned)
    return " ".join(tokens)


async def run_single_clip(
    item: dict,
    provider: str,
    mode: str,
    sector_strategy: str = "all",
) -> dict:
    wav_path = AUDIO_DIR / item["audio_file"]
    events: list[dict] = []

    async def on_event(evt: dict) -> None:
        events.append(evt)

    if mode == "optimized" and sector_strategy == "oracle":
        sector = item.get("sector", "all")
    else:
        sector = "all"

    session = create_asr_session(provider=provider, mode=mode, sector=sector, emit=on_event)
    await session.start()
    async for chunk in stream_audio_realtime(wav_path, chunk_ms=50, trailing_silence_ms=650):
        await session.send_audio(chunk)
    await session.finalize()
    await session.close()

    finals = [e for e in events if e.get("type") == "final"]
    interims = [e for e in events if e.get("type") == "interim"]

    transcript = " ".join(f["final_text"] for f in finals).strip()
    raw_transcript = " ".join(f["raw_text"] for f in finals).strip()
    interim_ms = (
        interims[0]["interim_latency_ms"]
        if interims
        else (finals[0]["interim_latency_ms"] if finals else 0.0)
    )
    final_ms = max((float(f["final_latency_ms"]) for f in finals), default=0.0)
    post_ms = sum(float(f.get("post_process_ms", 0.0)) for f in finals)
    cursor_lags = [float(e["cursor_lag_ms"]) for e in interims + finals if e.get("cursor_lag_ms") is not None]
    avg_cursor_lag = statistics.mean(cursor_lags) if cursor_lags else 0.0

    hits, total, missing = compute_fta(transcript, item["financial_terms"])
    wer_val = jiwer.wer(normalize_for_wer(item["text"]), normalize_for_wer(transcript)) if transcript else 1.0

    return {
        "id": item["id"],
        "mode": mode,
        "sector": sector,
        "utterance_count": len(finals),
        "expected": item["text"],
        "raw_asr": raw_transcript,
        "transcript": transcript,
        "fta_hits": hits,
        "fta_total": total,
        "fta_pct": round((hits / total) * 100.0, 1) if total else 100.0,
        "missing_terms": missing,
        "wer_pct": round(wer_val * 100.0, 2),
        "interim_latency_ms": round(interim_ms, 2),
        "final_latency_ms": round(final_ms, 2),
        "post_process_ms": round(post_ms, 3),
        "cursor_lag_ms": round(avg_cursor_lag, 2),
    }


def summarize_mode(results: list[dict]) -> dict:
    total_hits = sum(r["fta_hits"] for r in results)
    total_terms = sum(r["fta_total"] for r in results)
    interims = [r["interim_latency_ms"] for r in results]
    finals = [r["final_latency_ms"] for r in results]
    posts = [r["post_process_ms"] for r in results]
    cursors = [r["cursor_lag_ms"] for r in results]
    wers = [r["wer_pct"] for r in results]
    refs = [normalize_for_wer(r["expected"]) for r in results]
    hyps = [normalize_for_wer(r["transcript"]) for r in results]
    corpus_wer = jiwer.wer(refs, hyps) if results else 0.0
    return {
        "fta_pct": round((total_hits / total_terms) * 100.0, 1) if total_terms else 0.0,
        "fta_hits": total_hits,
        "fta_total": total_terms,
        "avg_wer_pct": round(statistics.mean(wers), 2) if wers else 0.0,
        "corpus_wer_pct": round(corpus_wer * 100.0, 2),
        "interim_p50_ms": round(percentile(interims, 50), 1),
        "interim_p95_ms": round(percentile(interims, 95), 1),
        "final_p50_ms": round(percentile(finals, 50), 1),
        "final_p95_ms": round(percentile(finals, 95), 1),
        "post_p50_ms": round(percentile(posts, 50), 2),
        "post_p95_ms": round(percentile(posts, 95), 2),
        "cursor_p50_ms": round(percentile(cursors, 50), 1),
    }


async def run_benchmark(provider_arg: str, sector_strategy: str = "all") -> dict:
    provider = resolve_provider(provider_arg)
    items = json.loads((EVAL_DIR / "test_sentences.json").read_text(encoding="utf-8"))

    # Verify all WAV clips exist
    for item in items:
        wav_path = AUDIO_DIR / item["audio_file"]
        if not wav_path.exists():
            raise FileNotFoundError(
                f"Missing audio file {wav_path}. Run `python evaluation/generate_audio.py` first."
            )

    print(
        f"\nRunning InvestKode Streaming Benchmark | Provider: {provider} "
        f"| Sector: {sector_strategy} | Clips: {len(items)}\n"
    )

    baseline_rows: list[dict] = []
    optimized_rows: list[dict] = []

    for item in items:
        b = await run_single_clip(item, provider=provider, mode="baseline", sector_strategy=sector_strategy)
        o = await run_single_clip(item, provider=provider, mode="optimized", sector_strategy=sector_strategy)
        baseline_rows.append(b)
        optimized_rows.append(o)
        print(f"[{item['id']}] Baseline FTA: {b['fta_pct']}% | WER: {b['wer_pct']}% | Missing: {b['missing_terms']}")
        print(f"[{item['id']}] Optimized FTA: {o['fta_pct']}% | WER: {o['wer_pct']}% | Missing: {o['missing_terms']}")
        print(f"          Baseline -> {b['transcript']}")
        print(f"          Optimized -> {o['transcript']}\n")

    # Negative control check on non-financial English
    neg_wav = AUDIO_DIR / "neg_01_coffee.wav"
    neg_transcript = ""
    if neg_wav.exists():
        neg_events: list[dict] = []

        async def _on_neg(e: dict) -> None:
            neg_events.append(e)

        sess = create_asr_session(provider=provider, mode="optimized", sector="all", emit=_on_neg)
        await sess.start()
        async for chunk in stream_audio_realtime(neg_wav, chunk_ms=50, trailing_silence_ms=650):
            await sess.send_audio(chunk)
        await sess.finalize()
        await sess.close()
        neg_transcript = " ".join(e["final_text"] for e in neg_events if e.get("type") == "final")
        print(f"[neg_01_coffee] Optimized -> {neg_transcript}")

    b_sum = summarize_mode(baseline_rows)
    o_sum = summarize_mode(optimized_rows)

    print("\n### Benchmark Summary (Markdown)\n")
    print("| Metric | Baseline (Raw ASR) | Optimized Pipeline |")
    print("|---|---:|---:|")
    print(f"| Financial Term Accuracy (FTA) | {b_sum['fta_pct']}% ({b_sum['fta_hits']}/{b_sum['fta_total']}) | **{o_sum['fta_pct']}%** ({o_sum['fta_hits']}/{o_sum['fta_total']}) |")
    print(f"| Word Error Rate (Corpus / Avg WER) | {b_sum['corpus_wer_pct']}% / {b_sum['avg_wer_pct']}% | **{o_sum['corpus_wer_pct']}% / {o_sum['avg_wer_pct']}%** |")
    print(f"| Interim Latency (P50 / P95) | {b_sum['interim_p50_ms']} ms / {b_sum['interim_p95_ms']} ms | {o_sum['interim_p50_ms']} ms / {o_sum['interim_p95_ms']} ms |")
    print(f"| Finalization Latency (P50 / P95) | {b_sum['final_p50_ms']} ms / {b_sum['final_p95_ms']} ms | {o_sum['final_p50_ms']} ms / {o_sum['final_p95_ms']} ms |")
    print(f"| Post-Process Overhead (P50 / P95) | 0.00 ms / 0.00 ms | **{o_sum['post_p50_ms']} ms / {o_sum['post_p95_ms']} ms** |")

    report = {
        "provider": provider,
        "sector_strategy": sector_strategy,
        "summary": {"baseline": b_sum, "optimized": o_sum},
        "negative_control": neg_transcript,
        "details": {"baseline": baseline_rows, "optimized": optimized_rows},
    }
    out_path = EVAL_DIR / "benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved detailed results to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="InvestKode Streaming ASR Benchmark")
    parser.add_argument("--provider", default="auto", choices=["auto", "deepgram", "sarvam", "local"])
    parser.add_argument("--sector", default="all", choices=["all", "oracle"])
    args = parser.parse_args()
    asyncio.run(run_benchmark(args.provider, sector_strategy=args.sector))


if __name__ == "__main__":
    main()
