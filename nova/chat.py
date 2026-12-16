"""Interactive terminal chat for a trained Nova AI checkpoint."""

from __future__ import annotations

import argparse

from .runtime import generate_reply, load_runtime


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a trained Nova AI checkpoint.")
    parser.add_argument("--model", required=True, help="Hugging Face checkpoint directory.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50, help="0 disables top-k sampling.")
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument(
        "--system",
        default="You are Nova AI, a helpful assistant. Be clear, honest, and concise.",
    )
    args = parser.parse_args()
    model, tokenizer, device = load_runtime(args.model, args.device, args.dtype)
    messages = [{"role": "system", "content": args.system}]
    print(
        f"Nova AI loaded on {device}. Commands: /help, /reset, /exit. "
        "Older turns are trimmed automatically to fit the model context."
    )

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not user_text:
            continue
        if user_text.lower() in {"/exit", "/quit"}:
            break
        if user_text.lower() == "/reset":
            messages = [{"role": "system", "content": args.system}]
            print("Conversation reset.")
            continue
        if user_text.lower() == "/help":
            print("Commands: /help, /reset, /exit, /quit")
            print(
                f"Generation: max_new_tokens={args.max_new_tokens}, "
                f"temperature={args.temperature}, top_p={args.top_p}, "
                f"top_k={args.top_k}, repetition_penalty={args.repetition_penalty}"
            )
            continue

        messages.append({"role": "user", "content": user_text})
        try:
            reply, _, _ = generate_reply(
                model, tokenizer, device, messages,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
            )
        except Exception as exc:
            messages.pop()
            print(f"Generation failed: {exc}")
            continue
        print(f"\nNova AI: {reply}")
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
