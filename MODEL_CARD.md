# Nova AI 0.8B — model card

## Status

**Architecture and training code only. No trained model weights have been published.**

The current configuration describes 801,443,328 trainable parameters. A random initialization is not a useful conversational model. Do not use this repository's configuration as evidence of measured capabilities.

## Intended use

Research and educational development of a compact causal language model, including tokenizer training, pretraining experiments, evaluation and GGUF conversion.

## Architecture

Decoder-only Llama-compatible Transformer; 22 layers; hidden size 1,536; 24 query heads; 6 key/value heads; SwiGLU intermediate size 5,632; RMSNorm; RoPE; 32K byte-level BPE vocabulary; 4K context.

## Training data

No dataset is included. Users must supply datasets and document source, license, version, filtering, deduplication and privacy review. A future model card must describe the actual corpus and training run.

## Evaluation

No benchmark results are available. Future releases should include held-out validation loss, benchmark dataset versions, prompt formats, scoring methods and limitations.

## Limitations and risks

Knowledge, language coverage, factuality, safety behaviour and instruction following are unknown until training and evaluation are completed. A 0.8B model is capacity-limited and may produce incorrect or fabricated text. Do not rely on outputs for high-impact decisions.
