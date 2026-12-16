# Third-party notices and inspirations

Nova AI is an independent implementation. The upstream repositories listed below were inspected for engineering patterns and compatibility design. Their source files are not vendored or copied wholesale into this repository. Published licenses were checked on 2026-12-16.

| Project | Repository | Published license | Areas studied |
|---|---|---|---|
| nanoGPT | https://github.com/karpathy/nanoGPT | MIT | Decoder-only GPT design, training loop, scheduling and checkpoints |
| MiniMind | https://github.com/jingyaogong/minimind | Apache-2.0 | From-scratch tokenizer/model workflow, staged training and resumable checkpoints |
| LitGPT | https://github.com/Lightning-AI/litgpt | Apache-2.0 | Config-driven model engineering, pretraining organization, precision and export workflows |
| llama.cpp | https://github.com/ggml-org/llama.cpp | MIT | External converter and quantizer invoked by the GGUF export script |

This table provides attribution for reference and interoperability context; it does not imply endorsement or that those projects contain Nova AI code. If upstream source code is incorporated later, its license text, copyright notices and modified-file notices must be added before distribution.

Runtime dependencies retain their own licenses and terms. llama.cpp is fetched separately by the export script and remains under its own license.
