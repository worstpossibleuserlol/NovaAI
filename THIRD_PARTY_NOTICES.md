# Third-party notices and inspirations

Nova AI is an independent implementation. The upstream repositories listed below were inspected for engineering patterns and compatibility design. Their source files are not vendored or copied wholesale into this repository. Published licenses were checked on 2026-12-16.

| Project | Repository | Published license | Areas studied |
|---|---|---|---|
| nanoGPT | https://github.com/karpathy/nanoGPT | MIT | Decoder-only GPT design, training loop, scheduling and checkpoints |
| MiniMind | https://github.com/jingyaogong/minimind | Apache-2.0 | From-scratch tokenizer/model workflow, staged training and resumable checkpoints |
| LitGPT | https://github.com/Lightning-AI/litgpt | Apache-2.0 | Config-driven model engineering, pretraining organization, precision and export workflows |
| llama.cpp | https://github.com/ggml-org/llama.cpp | MIT | External converter and quantizer invoked by the GGUF export script and pretrained GGUF inference runtime |\n| Qwen3.5-0.8B | https://huggingface.co/Qwen/Qwen3.5-0.8B | Apache-2.0 | Optional pretrained 0.8B runtime model; not trained by Nova AI |\n| ggml-org Qwen3.5-0.8B GGUF | https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF | Apache-2.0 (as declared by the model repository) | Upstream GGUF conversion used by the documented ready-to-run runtime option |

This table provides attribution for reference and interoperability context; it does not imply endorsement or that those projects contain Nova AI code. If upstream source code is incorporated later, its license text, copyright notices and modified-file notices must be added before distribution.

Runtime dependencies retain their own licenses and terms. llama.cpp is fetched separately by the export script and remains under its own license.
\n## Pretrained model attribution\n\nThe optional ready-to-run GGUF runtime uses Qwen3.5-0.8B published by Qwen and the GGUF conversion published by ggml-org. The upstream model repository declares Apache-2.0. This attribution does not transfer ownership of those weights to Nova AI, and Nova AI's MIT source license does not replace the upstream model license. Consult the upstream repositories for the complete license texts, notices, model limitations and any updated terms before redistributing model files.\n