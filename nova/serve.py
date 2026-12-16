"""Validated local OpenAI-style API for a trained Nova AI checkpoint."""

from __future__ import annotations

import argparse
import math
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
    model_id = getattr(model.config, "nova_model_name", "nova-ai")
    context_length = int(getattr(model.config, "max_position_embeddings", 4096))
    app = FastAPI(title="Nova AI API", version="0.2.0")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": model_id,
            "device": str(device),
            "context_length": context_length,
        }

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [{
                "id": model_id,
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
        if len(messages) > 128:
            raise HTTPException(status_code=400, detail="at most 128 messages are accepted")
        if body.get("stream", False) is not False:
            raise HTTPException(status_code=400, detail="streaming responses are not supported yet")
        requested_model = body.get("model")
        if requested_model is not None and requested_model != model_id:
            raise HTTPException(status_code=404, detail=f"model not found: {requested_model}")

        normalized = []
        for message in messages:
            if not isinstance(message, dict):
                raise HTTPException(status_code=400, detail="each message must be an object")
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                raise HTTPException(
                    status_code=400,
                    detail="messages need system/user/assistant roles and string content",
                )
            normalized.append({"role": role, "content": content})

        max_tokens = body.get("max_tokens", body.get("max_completion_tokens", 256))
        temperature = body.get("temperature", 0.7)
        top_p = body.get("top_p", 0.9)
        top_k = body.get("top_k", 50)
        repetition_penalty = body.get("repetition_penalty", 1.05)
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
            raise HTTPException(status_code=400, detail="max_tokens must be an integer")
        if not 1 <= max_tokens < context_length:
            raise HTTPException(
                status_code=400,
                detail=f"max_tokens must be between 1 and {context_length - 1}",
            )
        if (
            not isinstance(temperature, (int, float)) or isinstance(temperature, bool)
            or not math.isfinite(float(temperature)) or temperature < 0
        ):
            raise HTTPException(
                status_code=400, detail="temperature must be finite and non-negative"
            )
        if (
            not isinstance(top_p, (int, float)) or isinstance(top_p, bool)
            or not math.isfinite(float(top_p)) or not 0 < top_p <= 1
        ):
            raise HTTPException(
                status_code=400, detail="top_p must be greater than 0 and at most 1"
            )
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
            raise HTTPException(status_code=400, detail="top_k must be a non-negative integer")
        if (
            not isinstance(repetition_penalty, (int, float))
            or isinstance(repetition_penalty, bool)
            or not math.isfinite(float(repetition_penalty))
            or repetition_penalty <= 0
        ):
            raise HTTPException(
                status_code=400, detail="repetition_penalty must be finite and greater than 0"
            )

        try:
            answer, prompt_tokens, completion_tokens = generate_reply(
                model,
                tokenizer,
                device,
                normalized,
                max_new_tokens=max_tokens,
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=top_k,
                repetition_penalty=float(repetition_penalty),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            print(f"Nova generation error: {type(exc).__name__}: {exc}")
            raise HTTPException(status_code=500, detail="Nova AI generation failed") from exc

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "length" if completion_tokens >= max_tokens else "stop",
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
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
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
