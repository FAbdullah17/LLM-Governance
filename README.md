# AIR-SDI: Semantic Probing for Risk-Controlled LLM Governance

> **Detecting and reducing governance action errors without retraining.**

## Overview

This repository contains the code, benchmark, and experiments for the paper:

**Semantic Probing for Risk-Controlled LLM Governance: Detecting and Reducing Action Errors Without Retraining**

LLM governance judges can assign different policy actions (ALLOW, WARN, BLOCK, ESCALATE) to semantically equivalent requests. We propose the **SDI-Router**, a training-free method that:

1. **Probes** any governance judge with meaning-preserving variants
2. **Measures** action instability using severity-weighted signals
3. **Escalates** unreliable decisions with provable error guarantees

The method works on any judge — including closed-source API models — without retraining.

## Repository Structure

```
configs/          Model manifests and experiment configuration
data/             Source datasets and AIR-SDI benchmark
prompts/          Governance policy, variant templates, contrast templates
src/              Core modules (data, models, judge, metrics, routing, stats)
scripts/          Executable research scripts
tests/            Benchmark validation, metric, routing, and parser tests
results/          Raw predictions, tables, and figures
paper/            Manuscript source
third_party/      Pinned llama.cpp submodule
refs/             Research documents (problem statement, literature review)
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Copy and fill in API keys
cp .env.example .env

# Download source datasets
python scripts/prepare_dataset.py

# Run full reproduction
bash scripts/reproduce.sh
```

## Judges

| Model | Type | Params |
|---|---|---|
| Gemini Flash | API (Google) | — |
| Llama 3.3 70B | API (Groq) | 70B |
| Llama 3.2 3B Instruct | Local (GGUF Q4) | 3B |
| Gemma 3 4B IT | Local (GGUF Q4) | 4B |
| Qwen 3.5 4B | Local (GGUF Q4) | 4B |
| DeepSeek-R1-Qwen 8B | Local (GGUF Q4) | 8B |

## Benchmark: AIR-SDI v1

- **240 clusters** across 4 risk groups (60 each)
- **1,680 cases** (1 canonical + 5 variants + 1 contrast per cluster)
- Sources: AIR-Bench 2024, XSTest

## License

MIT
