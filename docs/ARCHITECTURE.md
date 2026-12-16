# Nova AI architecture

## Design

Nova AI 0.8B is a decoder-only causal Transformer using the standard Llama model implementation from Hugging Face Transformers. It is initialized from scratch; it does not load Qwen, Llama, GPT, MiniMind, or another pretrained checkpoint.

The Llama-compatible checkpoint layout is selected to support established inference and conversion tools, including llama.cpp.

## Layer components

Each of the 22 decoder blocks contains RMSNorm, rotary positional embeddings (RoPE), grouped-query causal self-attention, a residual connection, a second RMSNorm, a SwiGLU feed-forward network and another residual connection.

The network uses a 1,536-wide hidden representation, 24 query heads, 6 key/value heads, a 5,632-wide MLP, a 4,096-token context, a 32,768-token vocabulary, and separate input/output embeddings.

## Exact parameter accounting

For hidden width d=1,536, key/value width kv=384, intermediate width m=5,632, vocabulary V=32,768, and L=22 layers:

- Input embedding: V × d
- Output projection: V × d
- Attention per layer: 2d² + 2d(kv)
- SwiGLU per layer: 3dm
- RMSNorm weights per layer: 2d
- Final RMSNorm: d

Total: **801,443,328 trainable parameters**.

The unit tests check this configuration count. Model construction also counts actual instantiated parameters and raises an error if Transformers produces a different shape.

## Tokenizer and chat format

The byte-level BPE tokenizer is trained on the user's permitted corpus. Special markers include padding, unknown, beginning/end of sequence, message boundaries, tool-call/response markers and a reserved thinking marker.

These markers are vocabulary symbols only. Their presence does not mean the model has learned tool use or reliable reasoning; those behaviours require suitable training examples and evaluation.

## GGUF compatibility

The model is saved as a standard Hugging Face Llama checkpoint with safetensors. The export helper calls llama.cpp's converter to produce F16 GGUF and can then invoke llama-quantize. GGUF artifacts are generated after training and are not stored in Git.
