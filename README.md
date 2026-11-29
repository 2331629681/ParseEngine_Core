<div align="center">

# ParseEngine Core

**Deterministic structured-JSON extraction pipeline for long Chinese documents using local Ollama models.**

<p>
  <a href="README_ZH.md">简体中文</a> ·
  <a href="CODE_TEARDOWN_TUTORIAL.md">源码拆解教程</a> ·
  <a href="#pipeline-architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a>
</p>

<p>
  <a href="https://github.com/Daemon0228/ParseEngine_Core/actions/workflows/ci.yml"><img src="https://github.com/Daemon0228/ParseEngine_Core/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Runtime-Ollama_(Local_LLM)-0f766e?style=flat-square" alt="Ollama" />
  <img src="https://img.shields.io/badge/License-MIT-2563eb?style=flat-square" alt="MIT License" />
</p>

</div>

---

## Overview

Extracting reliable structured JSON from long Chinese documents with small local LLMs often fails due to context truncation, markdown-wrapped JSON prose, duplicate entities across chunk boundaries, and inconsistent field formatting.

**ParseEngine Core** solves this with a modular 4-stage pipeline that separates **probabilistic LLM extraction** from **deterministic chunking, merging, and normalization**.

---

## Pipeline Architecture

```mermaid
flowchart LR
    Doc["Long Chinese Text"] --> C["1. Overlapping Chunker<br/>(src/chunker.py)"]
    C --> E["2. Per-Chunk LLM Extractor<br/>(src/llm_extractor.py + RobustJsonParser)"]
    E --> M["3. Deterministic Merger<br/>(src/merger.py)"]
    M --> N["4. Field Normalizer<br/>(src/normalizer.py)"]
    N --> Out["Validated Structured JSON"]
```

### Module Breakdown

| Module | Responsibility | Tests |
| :--- | :--- | :--- |
| `src/chunker.py` | Splits long Chinese text into overlapping windows while preserving boundary context | `tests/test_chunker.py` |
| `src/llm_extractor.py` | Invokes local Ollama models and recovers valid JSON via `RobustJsonParser` (strips prose & code fences) | `tests/test_llm_extractor.py` |
| `src/merger.py` | Deterministically merges multi-chunk JSON records without hallucinated overwrites | `tests/test_merger.py` |
| `src/normalizer.py` | Normalizes dates, numbers, and domain fields into canonical output schemas | `tests/test_normalizer.py` |
| `CODE_TEARDOWN_TUTORIAL.md` | Line-by-line engineering walkthrough of the full pipeline | — |

---

## Quick Start

1. Start [Ollama](https://ollama.com/) locally and pull a model (e.g., `qwen2.5:7b`):

```bash
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
python main.py --model qwen2.5:7b
```

`main.py` ships with a built-in Chinese sample text and prints the raw per-chunk extraction, merged structure, and final normalized JSON step by step.

---

## Running Unit Tests

All unit tests run completely offline without needing a live Ollama instance:

```bash
python -m pytest -v
```

## License

Released under the [MIT License](LICENSE).
