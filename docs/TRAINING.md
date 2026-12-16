# Nova AI training guide

## Training stages

1. **Tokenizer training:** learn byte-level BPE from a permitted text corpus.
2. **Data preparation and audit:** validate JSONL records, pack token streams, inspect duplicates and check for train/validation leakage.
3. **Pretraining:** next-token prediction from random initialization.
4. **Instruction tuning:** teach the pretrained base to respond to user/assistant examples. This stage is not included in the baseline trainer.
5. **Evaluation and safety review:** use held-out data, task benchmarks, contamination checks and safety evaluations before release.
6. **Export:** save Hugging Face safetensors and generate GGUF using llama.cpp.

Do not skip held-out validation. Do not evaluate only on training data.

## Data format

Each JSONL line must be an object. Supported examples:

    {"text":"A clean document paragraph."}
    {"prompt":"Question: ...","completion":"Answer: ..."}
    {"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi."}]}
    {"conversations":[{"from":"human","value":"Hello"},{"from":"gpt","value":"Hi."}]}

The repository does not bundle datasets. Check each dataset's license, terms, privacy status, quality, duplication level and suitability. Keep a source manifest with URLs, versions, licenses and filtering steps for every corpus.

## Recommended data workflow

First train the tokenizer from a permitted corpus:

    python -m nova.train_tokenizer --input data/raw/train.jsonl --output artifacts/tokenizer --vocab-size 32768

Then audit both splits:

    python -m nova.audit_data --train data/raw/train.jsonl --validation data/raw/validation.jsonl --tokenizer artifacts/tokenizer --output reports/dataset-audit.json

Review invalid_json, non_object_rows, empty_text_rows, duplicate_rows and train_validation_overlap. The --fail-on-invalid and --fail-on-duplicates flags turn these findings into a non-zero exit status. A clean audit does not establish licensing, factual quality, privacy or safety.

Prepare the packed token streams:

    python -m nova.prepare_data --train data/raw/train.jsonl --validation data/raw/validation.jsonl --tokenizer artifacts/tokenizer --output data/processed

This writes little-endian uint32 token files and a dataset_manifest.json. Training and validation must be separate files, and their tokenizer vocabulary and special token IDs must match the model configuration.

## Training stability and observability

The baseline trainer provides AdamW, warmup followed by cosine decay, gradient accumulation, global gradient clipping, CUDA bf16/fp16 mixed precision, gradient checkpointing, periodic validation loss and best/last resumable checkpoints.

It records:
- run_metadata.json: model configuration, arguments, environment, dataset and tokenizer file metadata.
- metrics.jsonl: step-level training loss, learning rate, throughput, validation loss and perplexity.
- best-training-state.pt and last-training-state.pt: model, optimizer, scaler and random-number-generator state.

Resume with the same output directory and original data/tokenizer files:

    python -m nova.train --config configs/nova-0.8b.json --tokenizer artifacts/tokenizer --data data/processed --out runs/nova-0.8b --max-steps 100000 --resume runs/nova-0.8b/last-training-state.pt

The run metadata check rejects changed configuration, data/tokenizer file metadata and critical optimizer settings. Do not edit or replace run inputs in place during a run.

The baseline is single-process. It is not an FSDP, DeepSpeed or multi-node trainer. The 0.8B model may exceed practical memory on a consumer GPU during full-parameter training. Monitor memory and throughput; low-bit inference quantization does not make full-precision training cheap.

## Held-out evaluation

Keep the test set separate from tokenizer fitting and pretraining. After training:

    python -m nova.evaluate --model runs/nova-0.8b/hf --input data/raw/test.jsonl --sequence-length 1024 --output reports/evaluation.json

The report includes token-weighted loss and perplexity, dataset path, examples, sequences and evaluated-token count. Perplexity is comparable only with the same tokenizer and evaluation protocol.

## Reproducibility and release checklist

Record the Git commit and model config; tokenizer files and vocabulary size; dataset source manifest, license, row count and token count; hardware, driver, CUDA, PyTorch and Transformers versions; batch size, sequence length, accumulation, optimizer, schedule, precision and seed; validation loss history and checkpoint hashes.

Before publishing, include independent evaluation, known limitations, dataset/weight license review, a safety assessment, and checksums for generated artifacts.

A successful training process is not proof of a high-quality assistant. Publish results only after evaluation on independent data and report the exact setup.
