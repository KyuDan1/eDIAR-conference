# eDIAR: Training-Free Open-Speaker Streaming Diarization via e-means

This repository contains the anonymous code release for **eDIAR**, a training-free open-speaker streaming speaker diarization and cross-recording speaker linking framework.

## Overview

eDIAR pairs a frozen fixed-slot neural diarizer (e.g., `nvidia/Nemotron-3-Diarization` or `nvidia/diar_streaming_sortformer_4spk-v2.1`) with:
1. **Capacity-aware spherical e-means splitting** (`src/clustering_methods.py`, `emeans_diar/clustering.py`): invokes official spherical e-means (`faiss_e_means/`) inside a slot only after all output slots are saturated.
2. **Slot-Anchored Persistent Speaker Memory (SAPM)** (`src/live_pipeline.py`, `emeans_diar/streaming.py`): bounds re-clustering to a 90 s sliding window with 10 s retroactive revision while maintaining persistent speaker prototypes via two-tier slot-to-global re-identification and frozen-frame accumulation.
3. **Frame-level cross-recording archive linking** (`eval/benchmarks/archive_link.py`): scales spherical e-means to 1.16 M frames and 1,251 speakers on CPU.

No model weights are stored in this repository; upstream pretrained weights are downloaded at runtime from their respective public repositories (see `NOTICE`).

## Repository Structure

- `emeans_diar/` — Installable Python package (clustering, offline/streaming pipeline, vendored `faiss_e_means/`, `nemotron_ref/`, `wespeaker_resnet.py`).
- `src/` — Core implementation (`clustering_methods.py`, `live_pipeline.py`, `pipeline_eval.py`, `live_server.py`, `live.html`).
- `examples/` — Minimal CLI example (`examples/diarize.py`).
- `eval/` — Scoring utilities (`score_rttm.py`), LibriSpeech-OpenSpk manifest & builder (`build_librispeech_openspk.py`, `manifests/`), unit tests (`tests/test_overlap_tracks.py`), and full benchmark scripts (`eval/benchmarks/`).
- `paper_scripts/` — Scripts to regenerate all paper tables and figures from result JSON files.

## Installation

```bash
pip install -r requirements.txt
# Optional: for the live WebSocket demo server
pip install -r requirements-live.txt
```

## Quick Start

### Diarize an audio file

```bash
# Streaming (1.04 s input buffer with SAPM)
python examples/diarize.py input.wav --out output.rttm

# Non-streaming (offline)
python examples/diarize.py input.wav --offline --out output.rttm
```

### Run the live microphone demo locally

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python src/live_server.py --host 127.0.0.1 --port 8123 --device cuda
```

Open `http://127.0.0.1:8123` in a browser after the server logs `models ready`.

### Run evaluation and tests

```bash
# Regression test for overlapped-speech track scoring
python -m unittest eval/tests/test_overlap_tracks.py

# Score RTTM hypotheses against references
python eval/score_rttm.py --ref-dir refs/ --hyp-dir hyps/ --per-recording
```

For benchmark dataset builders (`eval/benchmarks/`), set environment variables as needed:
- `EDIAR_ROOT`: repository root directory (defaults to auto-detected repo root)
- `LIBRISPEECH_TEST_CLEAN`: path to `LibriSpeech/test-clean`
- `VOXCELEB1_ROOT`: path to VoxCeleb1 audio root
- `HF_HOME`: Hugging Face cache directory

## License and Third-Party Notices

See `LICENSE` and `NOTICE` for license terms and third-party attributions.
