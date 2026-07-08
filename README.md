# Indic BPE Tokenizer

A **10,000-token shared BPE tokenizer** trained across four languages — **English, Hindi, Telugu, and Bhojpuri** — with temperature-balanced corpus weighting to minimize the fertility gap between languages.

## Objective

Build a single Byte-Pair Encoding tokenizer (vocab = 10,000) shared across four languages, then score it:

```
Score = 1000 / (X4 - X1)
```

where X1..X4 are the per-language fertilities (tokens/words) sorted ascending. The goal is to make all four fertilities land as close together as possible, keeping English at ~1.6.

## Languages

| Language | Script | Wiki Page |
|----------|--------|-----------|
| English | Latin | India |
| Hindi | Devanagari | भारत |
| Telugu | Telugu | భారతదేశం |
| Bhojpuri | Devanagari | भारत |

## Results

| Language | Fertility (tokens/word) |
|----------|------------------------|
| English | 2.094 |
| Hindi | 2.692 |
| Bhojpuri | 2.874 |
| Telugu | 3.258 |

- **Gap (X4 - X1):** 1.163
- **Score:** 859.7

## Dashboard

The project includes a fully interactive HTML dashboard (`docs/index.html`) with five tabs:

### Dashboard — Score Overview

![Dashboard](docs/images/dashboard.png)

Top-level KPI cards showing the final score, fertility gap, vocab size, and temperature. Includes a per-language fertility bar chart and the scoring formula breakdown.

### Live Tokenizer

![Live Tokenizer](docs/images/live-tokenizer.png)

Type or paste any text in English, Hindi, Telugu, or Bhojpuri and see it tokenized in real time with color-coded token spans. Each token shows its ID on hover.

### Live Training

![Live Training](docs/images/live-training.png)

An in-browser BPE training simulator. Adjust vocab size and temperature, edit per-language corpus text, and watch the merge log build up step by step with a live fertility comparison.

### Pipeline Demo

![Pipeline Demo](docs/images/pipeline-demo.png)

Step-by-step visualization of the full tokenizer pipeline: raw text → NFC normalization → script-aware pre-tokenization → byte-level encoding → BPE merge → final tokens.

### Vocabulary Explorer

![Vocabulary Explorer](docs/images/vocabulary.png)

Browse, search, and filter the full 10,000-token vocabulary. Tokens are tagged by script (Latin, Devanagari, Telugu, Special, Byte) with a donut chart showing the distribution.

## Architecture

```
Raw Text
    │
    ▼
Normalizer (NFC)               ← one canonical Unicode form
    │
    ▼
Script-Aware Pre-Tokenizer     ← regex splits by script (Latin / Devanagari / Telugu)
    │
    ▼
ByteLevel Encoding             ← GPT-2 style byte encoding per chunk
    │
    ▼
BPE Trainer                    ← learns 10,000 shared merges
    │
    ▼
Final Tokenizer
```

### Key Design Decisions

1. **Script-aware pre-tokenization** — A regex splits text so Devanagari and Latin runs are never in the same chunk. BPE can never fuse bytes from two scripts into one garbage token.

2. **NFC normalization inside the tokenizer** — Identical rules at train and eval time. Prevents composed/decomposed Unicode desync that silently wrecks Indic fertility.

3. **ZWNJ/ZWJ handling** — Invisible joiners stay attached to their word instead of splitting off as stray byte tokens.

4. **Temperature-balanced corpus weighting** — Each language's training share is proportional to `weight_i * (bytes_i ^ (1/T))`. English is starved (weight 0.35) so it stops hogging tokens; Telugu gets extra (weight 1.30).

## Project Structure

```
.
├── main.py                         # Full pipeline: fetch → train → balance → score
├── scripts/
│   ├── fetch.py                    # Phase 1: download Wikipedia "India" pages
│   ├── baseline.py                 # Phase 2: byte-level baseline measurement
│   ├── normalize_demo.py           # Phase 3: Unicode normalization experiments
│   ├── pretokenize_demo.py         # Phase 4: script-aware pre-tokenizer demo
│   ├── train_basic.py              # Phase 5: basic BPE training (equal weights)
│   └── balance.py                  # Phase 6: balanced training with temperature weighting
├── docs/
│   ├── index.html                  # Interactive dashboard (open in browser)
│   └── images/                     # Screenshots for README
│       ├── dashboard.png
│       ├── live-tokenizer.png
│       ├── live-training.png
│       ├── pipeline-demo.png
│       └── vocabulary.png
├── data/                           # Downloaded Wikipedia text (auto-generated)
├── out/                            # Output artifacts
│   ├── my_tokenizer.json           # Trained tokenizer
│   └── fertility_report.json       # Final scores
├── pyproject.toml
└── uv.lock
```

## Phased Approach

| Phase | Script | What It Does |
|-------|--------|-------------|
| 1 | `scripts/fetch.py` | Downloads raw Wikipedia text for all 4 languages |
| 2 | `scripts/baseline.py` | Measures byte-level fertility — the worst-case baseline to beat |
| 3 | `scripts/normalize_demo.py` | Explores Unicode normalization (NFC vs NFD, nukta, ZWJ/ZWNJ) |
| 4 | `scripts/pretokenize_demo.py` | Builds the script-aware regex pre-tokenizer |
| 5 | `scripts/train_basic.py` | Trains BPE with equal weights — fast but unbalanced |
| 6 | `scripts/balance.py` | Adds temperature weighting — starve English, feed Telugu |
| 7 | `main.py` | Full auto-balance loop with extra training articles |

## Quick Start

```bash
# Install dependencies
uv sync

# Run the full pipeline (downloads data, trains, balances, scores)
uv run main.py

# Run with auto-balance rounds
uv run main.py --rounds 4

# Offline demo (no network, uses baked-in text)
uv run main.py --offline-demo

# Run individual phases
uv run scripts/fetch.py              # Phase 1: download data
uv run scripts/baseline.py           # Phase 2: byte-level baseline
uv run scripts/normalize_demo.py     # Phase 3: normalization experiments
uv run scripts/pretokenize_demo.py   # Phase 4: pre-tokenizer demo
uv run scripts/train_basic.py        # Phase 5: basic BPE training
uv run scripts/balance.py            # Phase 6: balanced training
```

Open `docs/index.html` in a browser for the interactive dashboard.

## Dependencies

- Python >= 3.11
- [tokenizers](https://github.com/huggingface/tokenizers) — HuggingFace's Rust-backed BPE implementation
- [requests](https://requests.readthedocs.io/) — HTTP client for Wikipedia API
