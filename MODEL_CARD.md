# Nova AI 0.8B — model card

## Release status

**Two-track project.** The custom Nova-from-scratch checkpoint is still untrained and has no published weights. A separate, ready-to-run 0.8B GGUF runtime option is documented using the upstream Qwen3.5-0.8B model.

The configured architecture contains exactly **801,443,328 trainable parameters**. The model is initialized with random weights. A randomly initialized model is not a capable conversational assistant; this parameter count is not a quality or benchmark claim.

| Field | Current status |
|---|---|
| Model family | Nova AI |
| Size | 0.8B parameters |
| Architecture | Decoder-only, Llama-compatible Transformer |
| Initialization | Random; no pretrained checkpoint is loaded |
| Training | Pipeline implemented; full pretraining not yet completed |
| Instruction tuning | Not implemented in the baseline trainer |
| Weights | Not published |
| Custom Nova GGUF | Export pipeline implemented; no trained custom Nova GGUF artifact published |\n| Pretrained GGUF runtime | Qwen3.5-0.8B GGUF from ggml-org, Apache-2.0; run through llama.cpp |
| Benchmarks | No results available |

## Intended use

The repository is intended for research and educational development of a compact causal language model: tokenizer training, data preparation and audit, next-token pretraining, held-out evaluation, local inference, and GGUF conversion after training.

It is not currently intended for production use or high-impact decisions.

## Architecture

The configured network uses:

- 22 decoder layers
- Hidden size 1,536
- 24 query heads and 6 key/value heads (grouped-query attention)
- SwiGLU intermediate size 5,632
- RMSNorm and rotary positional embeddings
- 32,768-token byte-level BPE vocabulary
- 4,096-token context window
- Separate input embeddings and output projection

The custom from-scratch architecture uses the Llama model implementation from Hugging Face Transformers. Its fresh parameters are initialized by the model constructor; no pretrained weights are loaded into this custom architecture. Separately, the documented GGUF runtime option uses the upstream Qwen3.5-0.8B model, whose hybrid architecture and weights are not part of the custom Nova architecture.

## Training data

No dataset is bundled or downloaded automatically. The person training Nova must supply data they have permission to use and document its origin, version, license, filtering, deduplication and privacy review.

The repository supports JSONL text and conversation records. The dataset audit can identify malformed and empty rows, whitespace-normalized duplicate examples, and documents shared between the training and validation splits. An audit does not prove data ownership, licensing, factuality, privacy or safety.

## Training and evaluation

The included baseline trainer performs single-process next-token pretraining from random initialization. It includes AdamW, warmup and cosine learning-rate scheduling, gradient accumulation, clipping, mixed precision, gradient checkpointing, validation loss, resumable checkpoints, run metadata and machine-readable metrics.

The separate evaluation command reports token-weighted loss and perplexity on a supplied held-out JSONL file. No benchmark results or trained-model evaluation results are currently available. Future releases should state the actual corpus and training recipe, hardware, software versions, compute budget, evaluation dataset versions, prompt formats, scoring methods and limitations.

## GGUF and inference

For the custom Nova architecture, after a valid Hugging Face checkpoint has been trained and saved, the export script uses llama.cpp to produce F16 GGUF and optional Q4_K_M, Q5_K_M or Q8_0 quantized output. It verifies the GGUF magic bytes and records the exported file's size and SHA-256 checksum.\n\nFor an immediately usable 0.8B GGUF, the project documents the upstream [ggml-org/Qwen3.5-0.8B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF) model. This is a separate pretrained model under Apache-2.0, served by llama.cpp; it is not a checkpoint produced by Nova AI. See [docs/PRETRAINED_GGUF.md](docs/PRETRAINED_GGUF.md).

The project also contains a terminal chat interface and a local OpenAI-style API. These require an actual trained checkpoint. The API has no authentication and should remain on localhost unless separately protected.

## Limitations and risks

Knowledge, factuality, language coverage, instruction following, tool use, refusal behaviour and safety performance are unknown until a model is trained and evaluated. Tool and thinking markers in the tokenizer are only vocabulary symbols; they do not imply learned tool use or reasoning. A model of this size is capacity-limited and may produce incorrect or fabricated text.

Do not use future model outputs for medical, legal, financial, safety-critical or other high-impact decisions without independent verification.

## License and attribution

The source repository is MIT licensed. Dataset and eventual model-weight terms must be assessed separately. Engineering ideas from nanoGPT, MiniMind and LitGPT are acknowledged in THIRD_PARTY_NOTICES.md; their code is not copied wholesale into Nova AI. llama.cpp is fetched separately for GGUF conversion and retains its own license.
