"""Local OpenAI-style API for a trained Nova AI checkpoint."""

from __future__ import annotations

import argparse
import time
import uuid
from typing import Any

from .runtime import generate_reply, load_runtime


def create_app(model_path: str, device_name: str = "auto", dtype_name: str = "auto"):
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:
        raise RuntimeError('Install server extras with: pip install -e ".[server]"') from exc

    model, tokenizer, device = load_runtime(model_path, device_name, dtype_name)
    app = FastAPI(title="Nova AI API", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": "NovaAI-0.8B", "device": str(device)}

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [{
                "id": "nova-ai",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "nova-ai",
            }],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict[str, Any]):
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="messages must be a non-empty array")
        normalized = []
        for message in messages:
            if not isinstance(message, dict):
                raise HTTPException(status_code=400, detail="each message must be an object")
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                raise HTTPException(
                    status_code=400,
                    detail="messages need role system/user/assistant and string content",
                )
            normalized.append({"role": role, "content": content})

        max_tokens = int(body.get("max_tokens", 256))
        temperature = float(body.get("temperature", 0.7))
        top_p = float(body.get("top_p", 0.9))
        if not 1 <= max_tokens <= 4096:
            raise HTTPException(status_code=400, detail="max_tokens must be between 1 and 4096")
        if not 0.0 <= top_p <= 1.0 or temperature < 0:
            raise HTTPException(status_code=400, detail="invalid temperature or top_p")

        try:
            answer, prompt_tokens, completion_tokens = generate_reply(
                model, tokenizer, device, normalized,
                max_new_tokens=max_tokens, temperature=temperature, top_p=top_p
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "nova-ai"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Nova AI on a local HTTP API.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    args = parser.parse_args()
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit('Install server dependencies with: pip install -e ".[server]"') from exc
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("WARNING: API has no authentication. Do not expose it publicly without protection.")
    uvicorn.run(
        create_app(args.model, args.device, args.dtype),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
