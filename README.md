<div align="center">
  <img src="assets/nova-banner.svg" alt="Nova AI" width="100%">
  <p><strong>An open 0.8B model project with a ready-to-run pretrained GGUF path.</strong></p>
  <p>
    <img src="https://img.shields.io/badge/parameters-0.8B-7c5cff?style=for-the-badge" alt="0.8B parameters">
    <img src="https://img.shields.io/badge/architecture-Llama--compatible-18a999?style=for-the-badge" alt="Llama-compatible">
    <img src="https://img.shields.io/badge/GGUF-export%20pipeline-00a6fb?style=for-the-badge" alt="GGUF export">
  </p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/github/license/worstpossibleuserlol/NovaAI" alt="License"></a>
    <a href="https://github.com/worstpossibleuserlol/NovaAI/actions/workflows/ci.yml"><img src="https://github.com/worstpossibleuserlol/NovaAI/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <img src="https://img.shields.io/badge/status-training%20pipeline%20in%20development-orange" alt="Status">
  </p>
</div>

---

## What is Nova AI?

Nova AI has two clearly separated 0.8B tracks:

1. **Nova 0.8B from scratch:** the repository's own 801,443,328-parameter Llama-compatible architecture and training code. Its weights are randomly initialized; full pretraining is not complete.
2. **Nova GGUF runtime option:** a ready-to-run, openly licensed pretrained Qwen3.5-0.8B GGUF served through llama.cpp. This is an upstream model integrated as a runtime option, not a model independently trained by Nova AI.

The repository contains the custom model configuration, tokenizer-training pipeline, data preparation, pretraining loop, evaluation tools, interactive CLI, local API, and custom-checkpoint GGUF exporter. The pretrained GGUF option is downloaded from its upstream Hugging Face repository and is not stored in Git.

## Nova AI 0.8B

| Property | Configuration |
|---|---:|
| Parameters | **801,443,328** (about 0.80B) |
| Architecture | Decoder-only, Llama-compatible |
| Transformer layers | 22 |
| Hidden size | 1,536 |
| Attention heads | 24 query / 6 key-value (GQA) |
| MLP | SwiGLU, intermediate size 5,632 |
| Normalization | RMSNorm |
| Position encoding | RoPE |
| Tokenizer target | 32,768 byte-level BPE tokens |
| Context window | 4,096 tokens |
| Intended formats | Hugging Face safetensors and GGUF |

The parameter count is calculated from the configured tensor shapes and validated against the instantiated model. It is not a benchmark score.

### Project status

- [x] 0.8B architecture configuration and parameter-count validation
- [x] Random-weight model construction
- [x] Byte-level BPE tokenizer training
- [x] JSONL corpus preparation and train/validation token files
- [x] Pretraining loop with mixed precision, gradient accumulation, validation and resumable checkpoints
- [x] Small-model smoke tests and GitHub Actions workflow
- [x] Interactive chat CLI with top-k/top-p/repetition controls and context-aware history trimming
- [x] Validated local OpenAI-style chat API with explicit request limits
- [x] Held-out JSONL evaluation with token-weighted loss and perplexity reports
- [x] Dataset and training-run manifests for reproducibility
- [x] Dataset audit for malformed rows, duplicates and train/validation leakage
- [x] Hugging Face checkpoint and GGUF export tooling
- [ ] Full 0.8B pretraining on a licensed, high-quality corpus
- [ ] Instruction tuning, safety evaluation and independent benchmarks
- [ ] Publish verified model weights and quantized GGUF releases

**Important:** Until the final items are completed, Nova AI is a model-building codebase, not a production-quality assistant. There are no verified capability or benchmark claims.

## Quick start

### 1. Install

Use Python 3.10 or newer. Install a PyTorch build matching your machine and CUDA version using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

~~~bash
git clone https://github.com/worstpossibleuserlol/NovaAI.git
cd NovaAI
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
~~~

### 2. Prepare your data

Nova AI does not silently download a training corpus. Supply text you have permission to use. Keep raw data out of Git unless its license explicitly permits redistribution.

Supported JSONL rows:

~~~json
{"text":"A paragraph of clean training text."}
{"messages":[{"role":"user","content":"What is a black hole?"},{"role":"assistant","content":"A black hole is a region of spacetime..."}]}
~~~

Conversation rows may use either a messages or conversations array. Keep evaluation data separate from training data and remove private or sensitive information before training.

### 3. Train the tokenizer

~~~bash
python -m nova.train_tokenizer --input data/raw/train.jsonl --output artifacts/tokenizer --vocab-size 32768
~~~

The tokenizer trainer verifies the requested vocabulary size. A small corpus may not contain enough distinct text to reach 32K tokens; use a larger, varied corpus rather than silently changing the model vocabulary.

### 4. Audit the dataset

~~~bash
python -m nova.audit_data --train data/raw/train.jsonl --validation data/raw/validation.jsonl --output reports/dataset-audit.json
~~~

The audit reports malformed and empty rows, whitespace-normalized exact duplicates, and train/validation document overlap. Add `--tokenizer artifacts/tokenizer` for token estimates, or use `--fail-on-invalid` and `--fail-on-duplicates` to make it exit with an error when problems are found.

### 4. Prepare token files

~~~bash
python -m nova.prepare_data \
  --train data/raw/train.jsonl \
  --validation data/raw/validation.jsonl \
  --tokenizer artifacts/tokenizer \
  --output data/processed
~~~

This creates little-endian uint32 token streams for efficient random-window sampling and writes a machine-readable dataset manifest. Training and validation inputs must be different files.

### 5. Pretrain from random initialization

~~~bash
python -m nova.train \
  --config configs/nova-0.8b.json \
  --tokenizer artifacts/tokenizer \
  --data data/processed \
  --out runs/nova-0.8b \
  --max-steps 100000 \
  --batch-size 1 \
  --seq-len 1024 \
  --grad-accum 16 \
  --precision bf16
~~~

The trainer includes AdamW parameter groups, warmup plus cosine decay, gradient clipping, gradient checkpointing, mixed precision, periodic validation, resumable model/optimizer checkpoints, and a Hugging Face safetensors checkpoint at completion.

Resume an interrupted run with the same configuration and data:

~~~bash
python -m nova.train \
  --config configs/nova-0.8b.json \
  --tokenizer artifacts/tokenizer \
  --data data/processed \
  --out runs/nova-0.8b \
  --max-steps 100000 \
  --resume runs/nova-0.8b/last-training-state.pt
~~~

**Compute note:** 0.8B full-parameter pretraining requires substantial compute, memory, storage and a large corpus. The included trainer is a single-process baseline, not a distributed FSDP/DeepSpeed system. Example settings are not a guarantee that a particular GPU can run them.

### 6. Evaluate on held-out data

~~~bash
python -m nova.evaluate \
  --model runs/nova-0.8b/hf \
  --input data/raw/test.jsonl \
  --sequence-length 1024 \
  --output reports/evaluation.json
~~~

Use a test corpus that was not included in pretraining or tokenizer fitting. The report includes token-weighted negative log-likelihood, perplexity, examples and evaluated-token counts. Perplexity is only comparable with the same tokenizer and evaluation protocol.

### 7. Chat with a trained checkpoint

~~~bash
python -m nova.chat --model runs/nova-0.8b/hf --temperature 0.7 --top-p 0.9 --top-k 50
~~~

This command requires a trained checkpoint. Randomly initialized weights are not useful conversational AI.

### 8. Start the local API

~~~bash
pip install -e ".[server]"
python -m nova.serve --model runs/nova-0.8b/hf --host 127.0.0.1 --port 8000
~~~

Endpoints: /health, /v1/models and /v1/chat/completions. The server binds to localhost by default and has no authentication. Do not expose it publicly without authentication, rate limits and network protections.

### 9. Export GGUF

Install Git, CMake and a C++ build toolchain:

~~~bash
python scripts/export_gguf.py --model runs/nova-0.8b/hf --output dist --quantization Q4_K_M
~~~

The exporter obtains llama.cpp into vendor/llama.cpp if needed, builds its quantizer, converts the Hugging Face checkpoint to F16 GGUF, then creates the requested quantized file. It verifies the GGUF magic bytes and writes an export manifest with the artifact size and SHA-256 checksum. Supported options include F16, Q4_K_M, Q5_K_M and Q8_0.

GGUF files are generated artifacts and are not committed to this source repository. Export is only possible after a valid trained checkpoint exists.

## Useful engineering features

- **Config-first architecture:** model dimensions live in one JSON file and parameter count is validated.
- **Nova tokenizer:** byte-level BPE with explicit chat, end-of-turn and tool markers.
- **Flexible data ingestion:** plain text, prompt/completion and message-style JSONL.
- **Efficient storage:** uint32 token streams and random contiguous training windows.
- **Resumable training:** model, optimizer, scaler and step are checkpointed together.
- **Run observability:** run metadata plus append-only JSONL training and validation metrics.
- **Dataset provenance:** token counts, source paths, tokenizer size and file sizes recorded in a manifest.
- **Independent evaluation:** held-out token-weighted loss and perplexity reports, separate from training validation.
- **Context-aware chat:** old turns are trimmed while preserving the system prompt and newest request.
- **Safer API handling:** validates request types, sampling ranges, model IDs and context limits.
- **Portable checkpoints:** standard Llama-compatible Hugging Face config and safetensors.
- **GGUF pipeline:** scripted llama.cpp conversion and quantization.
- **Local API:** OpenAI-style chat-completions endpoint for compatible clients.
- **Automated checks:** configuration, model parameter count, data handling and tiny-model smoke tests.

## Open-source foundations

Nova AI studies useful engineering ideas from:

| Project | Ideas studied |
|---|---|
| [nanoGPT](https://github.com/karpathy/nanoGPT) | Causal language-model training, optimizer scheduling and diagnostics |
| [MiniMind](https://github.com/jingyaogong/minimind) | From-scratch tokenizer/model workflow, staged training and resumable checkpoints |
| [LitGPT](https://github.com/Lightning-AI/litgpt) | Config-driven model setup, precision practices and checkpoint organization |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF conversion, quantization and local inference |

These projects are **not copied wholesale or merged as complete repositories**. Their architectures and dependencies differ. Nova uses one coherent Llama-compatible training path and documents the concepts it adapts. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Repository layout

~~~text
NovaAI/
├── assets/                  # Project artwork
├── configs/                 # Model configurations
├── data/                    # Dataset format and licensing guide
├── docs/                    # Architecture and training notes
├── nova/                    # Model, tokenizer, data, trainer, chat, API
├── scripts/                 # Model inspection and GGUF export
├── tests/                   # Unit and smoke tests
└── .github/workflows/       # Continuous integration
~~~

## Roadmap

1. Complete reproducible pretraining and publish dataset manifest, configuration and loss curves.
2. Add supervised instruction tuning with a transparent data recipe.
3. Evaluate on held-out perplexity and public task benchmarks, reporting exact datasets and settings.
4. Add safety and refusal evaluations before releasing a chat-tuned model.
5. Publish F16 and quantized GGUF artifacts with checksums and model-card details.

## License

Nova AI source code is released under the MIT License. Dataset licenses and the eventual model-weight license must be reviewed separately. Third-party models, datasets and dependencies retain their own terms.
