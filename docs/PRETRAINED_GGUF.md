# Pretrained 0.8B GGUF runtime

Nova AI now documents a ready-to-run **0.8B pretrained GGUF option** while keeping its original from-scratch training track intact.

## Model source

- Upstream model: [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- Official GGUF conversion: [ggml-org/Qwen3.5-0.8B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF)
- License: Apache-2.0 (verify the upstream model card and license before redistribution).
- GGUF architecture: `qwen35`
- Published quantizations include Q4_0 (563 MB), Q8_0 (about 834 MB), and BF16 (about 1.56 GB). The exact Q4_0 file is [Qwen3.5-0.8B-Q4_0.gguf](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf). Its published SHA-256 is `57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf`.

This is an existing pretrained model, not weights trained by the Nova AI project. It is approximately 0.8B parameters and gives the project a real GGUF inference path without claiming that Nova's custom random-initialized checkpoint has been trained.

## Run it

Install a recent build of [llama.cpp](https://github.com/ggml-org/llama.cpp) that supports the Qwen3.5 (`qwen35`) architecture. Then run:

```bash
llama-cli -hf ggml-org/Qwen3.5-0.8B-GGUF:Q4_0
```

For a local OpenAI-compatible server:

```bash
llama-server -hf ggml-org/Qwen3.5-0.8B-GGUF:Q4_0 --host 127.0.0.1 --port 8080
```

The first run downloads the model from Hugging Face into the local cache. To save a standalone copy instead, use:\n\n```bash\ncurl -L -o Qwen3.5-0.8B-Q4_0.gguf https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf\n\n# Verify the downloaded file (Linux/macOS)\nsha256sum Qwen3.5-0.8B-Q4_0.gguf\n```\n\nExpected SHA-256: `57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf`. The public model download is free; it still uses internet bandwidth and local storage. Q4_0 is the smaller option. Q8_0 and BF16 are larger and need more memory.

If your llama.cpp build does not recognize `qwen35`, update llama.cpp to a recent release. Do not convert this model using Nova's Llama-compatible custom architecture code: Qwen3.5 uses a different hybrid architecture.

## How this relates to Nova AI

There are two clearly separated tracks:

1. **Nova 0.8B from scratch:** the repository's own 801,443,328-parameter Llama-compatible architecture, tokenizer, data pipeline, trainer, evaluator, and checkpoint exporter. Its weights are still untrained until someone completes pretraining.
2. **Nova GGUF runtime option:** the upstream pretrained Qwen3.5-0.8B model, served by llama.cpp. It is the practical ready-to-run 0.8B GGUF option today, but it must be credited as Qwen3.5 and must not be represented as independently trained Nova weights.

The current `nova.chat` and `nova.serve` commands load a Hugging Face checkpoint for the custom Nova architecture; they do not load GGUF files. Use llama.cpp for this GGUF runtime path.

## Redistribution

Do not upload upstream model weights into this repository or relicense them as MIT. Keep the upstream model name, source link, Apache-2.0 license attribution, and any required notices with redistributed copies. Nova AI's own source-code license does not replace the upstream model's license.
