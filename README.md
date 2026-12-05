# InvestKode — Low-Latency Indian Financial Voice Transcription

Real-time streaming ASR prototype optimized for Indian equity workflows, earnings calls (concalls), and financial terminology normalization.

---

## 1. Architecture & Key Engineering Choices

| Layer | Implementation | Purpose |
|---|---|---|
| **Primary Streaming ASR** | **Deepgram Nova-3** (`en-IN`, `endpointing=300`, `utterance_end_ms=1000`) | Cloud streaming ASR with ~466 ms cursor lag, <1 s P50 finalization, up to 500 tokens of `keyterm` prompting, and mid-stream `Configure` keyterm swapping. |
| **Alternative Cloud ASR** | **Sarvam AI Saaras v4** (`en-IN` Realtime WS) | Indian-English specialized realtime partial + final streaming (`SARVAM_API_KEY`, `/speech-to-text-realtime/ws`). |
| **Zero-Key Local Fallback** | **faster-whisper** (`tiny.en` `int8` + Adaptive RMS VAD) | Runs completely offline without API keys using pre-roll buffering, `450 ms` endpointing, non-blocking async decode, and `initial_prompt` biasing. |
| **Interim Stability** | **LocalAgreement-2** (Nguyen et al., 2020, `arXiv:2003.09891`) | Splits interim text into confirmed stable prefix (solid text) vs. trailing speculative words (muted italic) to eliminate transcript flicker. |
| **Financial Normalizer (< 5 ms)** | **Deterministic Aliases + Context-Gated Double Metaphone / RapidFuzz + Indian ITN** | Normalizes financial acronyms (`EBITDA`, `GNPA`, `QoQ`, `bps`), converts spoken numbers, formats Indian currency (`₹16,735 crore`, 3-2-2 lakh/crore grouping), and guards normal English prose via a ±6-token financial anchor window + protected word list. |
| **Telemetry & Replay** | **X − Y Cursor Lag** + Speech-Onset / EOS Timers + **50 ms Drift-Compensated Replay** | Tracks true streaming lag (`audio_sent_sec - transcript_cursor_sec`), interim latency, finalization latency, and nanosecond post-processing overhead across live mic and `.wav`/`.mp3` replay streams. |

### Repository Layout

```text
investkode-voice-asr/
├── README.md
├── .env.example
├── requirements.txt
├── backend/
│   ├── main.py            # FastAPI server, /ws/transcribe, /api/upload-audio, /api/samples
│   ├── asr_client.py      # Deepgram Nova-3, Sarvam, Local faster-whisper, LocalAgreement-2, X-Y telemetry
│   ├── lexicon.py         # Sector keyterm profiles (<500 tokens), phonetic index, financial anchors
│   ├── normalizer.py      # <5ms context-gated phonetic + Indian ITN normalizer
│   └── replay.py          # Real-time 50ms PCM16 streamer for .wav and .mp3 files (PyAV)
├── frontend/
│   └── index.html         # Live Mic (AudioWorklet 16kHz downsampler), Replay UI, Sector swap, Telemetry cards
├── evaluation/
│   ├── test_sentences.json
│   ├── generate_audio.py  # Synthesizes 16kHz Indian-English WAVs via edge-tts (Prabhat/Neerja)
│   ├── audio/             # Evaluation WAV clips + neg_01_coffee.wav
│   └── run_benchmark.py   # Reproducible Baseline vs. Optimized benchmark runner
└── tests/
    ├── test_normalizer.py
    └── test_pipeline.py
```

---

## 2. Quickstart (One-Command Local Run)

### Setup

```bash
cd investkode-voice-asr
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Optional: add `DEEPGRAM_API_KEY=...` (recommended for 2.4% WER cloud streaming) or `SARVAM_API_KEY=...` to `.env`. If neither key is set, `ASR_PROVIDER=auto` automatically runs on the local `faster-whisper` streaming engine.

### Start Server & Open UI

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open **http://127.0.0.1:8000** in Chrome/Edge:
- **Live Mic**: Click **Start Live Mic** and speak financial sentences; toggle **Sector Keyterms** mid-stream to trigger live Deepgram `Configure` / prompt updates.
- **Replay Audio File as Live Stream**: Choose any of the 8 evaluation `.wav` clips (or upload a `.wav`/`.mp3`) and click **Replay as Live Stream** to stream 50 ms PCM16 chunks in real time.

### Run Tests & Reproducible Benchmark

```bash
pytest -v tests/
python evaluation/run_benchmark.py --provider auto --sector all
# Or force Deepgram once DEEPGRAM_API_KEY is configured:
python evaluation/run_benchmark.py --provider deepgram --sector all
```

---

## 3. Benchmark Report (Baseline vs. Optimized)

Both benchmarks below were executed end-to-end on the 8 required evaluation sentences (`evaluation/audio/*.wav`, 16 kHz mono Indian-English neural speech) streamed in real time as 50 ms PCM16 chunks through the full session pipeline using `--sector all` (no oracle per-sentence sector hints).

### A. Live Cloud Pipeline — Deepgram Nova-3 (`en-IN`, Saved in `evaluation/benchmark_results.json`)

| Metric | Target | Baseline (Raw Nova-3) | Optimized Pipeline |
|---|---|---:|---:|
| **Financial Term Accuracy (FTA)** | ≥ 95% | 54.5% (24/44) | **97.7%** (43/44) |
| **Word Error Rate (Corpus / Avg WER)** | Minimize | 37.6% / 35.79% | **2.4% / 2.66%** |
| **Interim Latency (P50 / P95)** | < 500–800 ms | 1065.4 ms / 1119.4 ms | 1066.5 ms / 1157.1 ms *(~1 s DG interim cadence; 465.8 ms P50 cursor lag)* |
| **Finalization Latency (P50 / P95)** | < 1,500 ms | 876.1 ms / 1434.9 ms | **899.6 ms / 1434.8 ms** |
| **Post-Process Overhead (P50 / P95)** | < 100 ms | 0.00 ms / 0.00 ms | **1.16 ms / 4.73 ms** |

### B. Zero-Key Local Fallback — `faster-whisper` (`tiny.en`, `int8` CPU, `LOCAL_ENDPOINTING_MS=450`)

| Metric | Target | Baseline (Raw Whisper) | Optimized Pipeline |
|---|---|---:|---:|
| **Financial Term Accuracy (FTA)** | ≥ 95% | 50.0% (22/44) | **97.7%** (43/44) |
| **Word Error Rate (Corpus / Avg WER)** | Minimize | 34.4% / 34.21% | **7.2% / 7.46%** |
| **Interim Latency (P50 / P95)** | < 500–800 ms | 674.8 ms / 1161.0 ms | **674.4 ms** / 979.7 ms |
| **Finalization Latency (P50 / P95)** | < 1,500 ms | 1123.7 ms / 1233.8 ms | **1159.7 ms / 1293.6 ms** |
| **Post-Process Overhead (P50 / P95)** | < 100 ms | 0.00 ms / 0.00 ms | **1.32 ms / 4.10 ms** |

### Per-Sentence Summary & Over-Correction Guard

- **Deepgram Nova-3 Optimized** achieved **100.0% FTA** on Sentences 2–8 and **0.0% WER** on 6 of 8 sentences (`sent_02` through `sent_07`), fixing slips such as `"FY '27 CapEx"` → `"FY27 CAPEX"`, `"EV by EBITDA and three year revenue CAGR"` → `"EV/EBITDA and 3-year revenue CAGR"`, `"ARP euros to rupees 245 ... M and M and L and T"` → `"ARPU rose to ₹245 ... M&M and L&T"`, and `"PE multiples"` → `"P/E multiples"`.
- **Negative Control (`neg_01_coffee.wav`)**: Both providers transcribed `"I had a bit of coffee before the call."` verbatim with **0 false corrections** (alongside unit tests verifying normal English prose such as `"The bank changed its name."`, `"News reported a bit of rain today."`, and `"HDFC Bank credit card"` remain untouched).

### Failure Case Analysis (3 Observed Cases)

1. **`PAT` acoustic deletion in Sentence 1 (`Deepgram Nova-3`, single FTA miss: 43/44)**: Nova-3 transcribed `"Q3 FY26 PAT of rupees"` as `"Q3 FY26 of rupees"`, dropping the unstressed three-letter acronym `"PAT"` at the acoustic layer. Unlike Whisper's phonetically recoverable substitution (`"at of"` → `"PAT of"`), a deleted word has no surface token for post-processing to restore.
2. **Deepgram `/v1/listen` 1.0 s interim cadence (`Deepgram Nova-3`)**: Live WebSocket tracing on `sent_02_ebitda.wav` showed Deepgram Nova-3 emits `interim_results` on fixed ~1.0 s audio windows (`dur=1.0, 2.0, 3.0`), yielding `1066.5 ms` P50 speech-onset-to-first-partial from India to US endpoints even though steady-state cursor lag (`X − Y`) is **`465.8 ms` P50** and finalization is **`899.6 ms` P50**. (Local `faster-whisper` emits earlier interims at **`674.4 ms` P50**, at the cost of higher WER.)
3. **`NBFC` → `"in BFC"` & `"debt"` → `"dead"` (`Local faster-whisper` fallback)**: On CPU `tiny.en`, `"N-B-F-C"` split into `"in BFC"` (Sentence 8) and word-final devoicing turned `"debt"` into `"dead"` (Sentence 3); Deepgram Nova-3 (`keyterm=NBFC`) resolved both cleanly (`100%` FTA on Sentence 8, `0.0%` WER on Sentence 3).

---

## 4. Scaling Note: 50–100 Concurrent Live Earnings Calls

Right now, `/ws/transcribe` opens one ASR session per WebSocket client. To handle 50–100 concurrent live concalls without latency blowing up or overpaying for inference, I'd change a few things:

1. **One ASR stream per call, not per viewer (Pub/Sub fan-out):**
   In equity workflows, multiple analysts often listen to the same earnings call. Instead of tying `create_asr_session` to each client socket, I'd split call ingestion from delivery: one ingestion worker runs a single ASR stream per `call_id`, pushes normalized events to Redis Pub/Sub, and stateless WebSocket gateways fan them out to all listeners. If 500 analysts watch 50 calls, we still only pay for 50 ASR streams.

2. **Region placement and Opus on the uplink:**
   At 16 kHz mono PCM16, 100 streams take ~3.2 MB/s (~256 kbps each). Using Opus (~24–32 kbps) on the client/bridge uplink cuts ingress bandwidth ~8x. Also, our benchmark hit ~1.06 s first-interim latency partly from India-to-US round trips, so running the ingestion gateways in Mumbai (`ap-south-1`) and routing to APAC/India endpoints (or Sarvam `en-IN` / regional GPU workers) shaves ~150–250 ms of network RTT right away.

3. **Edge VAD gating (without breaking KeepAlive or lag telemetry):**
   Earnings calls have plenty of operator hold music and Q&A pauses. Running lightweight Silero VAD (~1 ms/chunk on CPU) before forwarding frames to Deepgram drops dead air and usually cuts billed ASR minutes by 25–40%. Two details in this codebase matter here: `DeepgramStreamSession` already sends a `KeepAlive` every 4 s so idle sockets stay open, and `UtteranceTelemetry` would need a wall-clock/dropped-silence offset instead of raw `audio_bytes_sent` so `cursor_lag_ms` stays accurate.

4. **Dynamic keyterms and market-close bursts:**
   Indian concalls cluster around 3:30–5:30 PM IST, causing sharp traffic spikes. When a call starts, a quick metadata lookup loads the active ticker, 5–10 sector peers, and core KPIs (~100–120 tokens, comfortably under Nova-3's 500-token cap) and swaps them mid-call via `Configure` if Q&A shifts sectors. Each session needs a bounded audio queue (dropping stale frames instead of OOMing workers if an upstream socket stalls) plus circuit-breaker failover across Deepgram, Sarvam, and self-hosted fallback.

5. **Cost control and moving local fallback off the API process:**
   At ~$0.0077/min for streaming Nova-3, 100 concurrent 1-hour calls cost ~$46/hr (~$28–$35/hr with VAD gating). For fallback or heavier volume, `LocalWhisperStreamSession` cannot stay on FastAPI's CPU threadpool, since 50+ streams would saturate CPU and queue behind each other. I'd move `faster-whisper` (`large-v3-turbo` / `distil-whisper`) onto separate L4 GPU workers with dynamic micro-batching (~15–25 VAD-gated streams per L4, so 3–5 L4s for 100 calls), and also route post-call batch transcripts there instead of paying live streaming rates.
