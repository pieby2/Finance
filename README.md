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

To serve **50–100 concurrent live concalls** with sub-second latency and predictable inference cost:

1. **Stateless WebSocket Gateway + Sticky Load Balancing**:
   - Each 16 kHz mono PCM16 audio stream consumes **256 kbps (~32 KB/s)**, or **~3.2 MB/s** aggregate across 100 concurrent calls.
   - Run 2–4 stateless FastAPI/Uvicorn workers behind an L4 WebSocket load balancer (e.g., NGINX / Envoy / Cloud Run with WebSocket session affinity). The `< 5 ms` Python normalizer (`normalizer.py`) and LocalAgreement tracker run completely in-process with negligible CPU (~1–2% per worker at 100 calls).
2. **Edge VAD Silence Gating (25–40% Cost Reduction)**:
   - Run lightweight **Silero VAD** (~1 ms/chunk on CPU) at the gateway before forwarding PCM frames to the cloud ASR WebSocket.
   - Earnings calls contain substantial operator hold times, Q&A handoffs, and multi-second analyst pauses; dropping non-speech frames after a short 300 ms hangover cuts billed ASR minutes by **25–40%** without hurting perceived latency.
3. **Dynamic Per-Call Keyterm Injection (Solving the 500-Token Cap)**:
   - Deepgram Nova-3 limits keyterms to 500 tokens per stream, whereas NSE/BSE span 5,000+ tickers.
   - When a call starts, query a small call-metadata service for the active company ticker, 5–10 sector peers, and sector KPIs (~50–80 terms, ~120 tokens), and issue WebSocket `Configure` updates whenever a multi-company analyst Q&A mentions a new peer group.
4. **Tiered Inference Cost Control**:
   - At ~$0.0077/min for streaming Nova-3, 100 concurrent 1-hour calls cost **~$46.20/hour** (or **~$28–$35/hour** with Silero VAD silence gating).
   - Route **live interactive analyst sessions** to low-latency cloud streaming (Deepgram Nova-3 / Sarvam Saaras v4) and route **post-call archival / batch transcripts** to self-hosted GPU `faster-whisper` workers (`large-v3-turbo` / `distil-whisper`) on spot L4/T4 GPUs for ~5× lower per-minute batch cost.
