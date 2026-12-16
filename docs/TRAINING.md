# Training guide

## Intended stages

1. **Tokenizer training:** learn byte-level BPE from a permitted text corpus.
2. **Pretraining:** next-token prediction from random initialization.
3. **Instruction tuning:** teach the pretrained base to respond to user/assistant examples. This stage is planned but is not included in the baseline trainer.
4. **Evaluation and safety review:** run held-out data, task benchmarks, contamination checks and safety evaluations before release.
5. **Export:** save Hugging Face safetensors and generate GGUF using llama.cpp.

Do not skip held-out validation. Do not evaluate only on training data.

## Data format

Each JSONL line must be an object. Supported examples:

    {"text":"A clean document paragraph."}
    {"prompt":"Question: ...","completion":"Answer: ..."}
    {"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi."}]}
    {"conversations":[{"from":"human","value":"Hello"},{"from":"gpt","value":"Hi."}]}

The repository does not bundle datasets. Check each dataset's license, terms, privacy status, quality, duplication level and suitability. Keep a source manifest with URLs, versions, licenses and filtering steps for every corpus.

## Training stability

The baseline trainer provides AdamW, linear warmup followed by cosine decay, gradient accumulation, global gradient clipping, CUDA bf16/fp16 mixed precision, gradient checkpointing, periodic validation loss and best/last resumable checkpoints.

The baseline is single-process. It is not an FSDP, DeepSpeed or multi-node trainer. The 0.8B model may exceed practical memory on a consumer GPU during full-parameter training. Monitor memory and throughput; low-bit inference quantization does not make full-precision training cheap.

## Reproducibility checklist

Record the Git commit and model config; tokenizer files and vocabulary size; dataset source manifest, license, row count and token count; hardware, driver, CUDA, PyTorch and Transformers versions; batch size, sequence length, accumulation, optimizer, schedule, precision and seed; validation loss history and checkpoint hashes.

A successful training process is not proof of a high-quality assistant. Publish results only after evaluation on independent data and report the exact setup.
