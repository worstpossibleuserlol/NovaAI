"""Train Nova's byte-level BPE tokenizer on user-supplied JSONL text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from .data import iter_jsonl_text

PAD, UNK, BOS = "<|pad|>", "<|unk|>", "<|bos|>"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOL_CALL, TOOL_RESPONSE, THINKING = "<|tool_call|>", "<|tool_response|>", "<|thinking|>"

# Put IM_END at ID 3: it is Nova's actual EOS token so chat generation stops at turn end.
EOS = IM_END
SPECIAL_TOKENS = [PAD, UNK, BOS, IM_END, IM_START, TOOL_CALL, TOOL_RESPONSE, THINKING]
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def train(input_path: Path, output_dir: Path, vocab_size: int, min_frequency: int) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Tokenizer training input not found: {input_path}")
    if vocab_size < 512:
        raise ValueError("vocab_size must be at least 512 for byte-level BPE.")
    if min_frequency < 1:
        raise ValueError("min_frequency must be at least 1.")
    tokenizer = Tokenizer(models.BPE(unk_token=UNK))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(iter_jsonl_text(input_path), trainer=trainer)
    actual_vocab_size = tokenizer.get_vocab_size()
    if actual_vocab_size != vocab_size:
        raise RuntimeError(
            f"Tokenizer produced {actual_vocab_size:,} tokens, but {vocab_size:,} were requested. "
            "Provide a larger and more varied corpus; Nova's config expects exactly 32K tokens."
        )

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token=UNK,
        bos_token=BOS,
        eos_token=EOS,
        pad_token=PAD,
        additional_special_tokens=[IM_START, TOOL_CALL, TOOL_RESPONSE, THINKING],
        model_max_length=4096,
        clean_up_tokenization_spaces=False,
    )
    fast.chat_template = CHAT_TEMPLATE
    if fast.eos_token_id != fast.convert_tokens_to_ids(IM_END):
        raise RuntimeError("Nova's EOS token must be the same token as the chat turn-end marker.")
    if len(fast) != vocab_size:
        raise RuntimeError(
            f"Fast tokenizer exposed {len(fast):,} tokens after special-token setup; "
            f"the configured model needs exactly {vocab_size:,}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(output_dir)
    manifest = {
        "tokenizer_type": "byte-level BPE",
        "vocab_size": len(fast),
        "requested_vocab_size": vocab_size,
        "special_tokens": {
            "pad": fast.pad_token_id,
            "unk": fast.unk_token_id,
            "bos": fast.bos_token_id,
            "eos": fast.eos_token_id,
            "im_start": fast.convert_tokens_to_ids(IM_START),
            "im_end": fast.convert_tokens_to_ids(IM_END),
            "tool_call": fast.convert_tokens_to_ids(TOOL_CALL),
            "tool_response": fast.convert_tokens_to_ids(TOOL_RESPONSE),
            "thinking": fast.convert_tokens_to_ids(THINKING),
        },
    }
    (output_dir / "nova-tokenizer.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(fast):,}-token Nova tokenizer to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Nova AI BPE tokenizer.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", default=Path("artifacts/tokenizer"), type=Path)
    parser.add_argument("--vocab-size", default=32768, type=int)
    parser.add_argument("--min-frequency", default=2, type=int)
    args = parser.parse_args()
    if args.vocab_size < 512:
        parser.error("--vocab-size must be at least 512 for byte-level BPE.")
    if args.min_frequency < 1:
        parser.error("--min-frequency must be at least 1.")
    train(args.input, args.output, args.vocab_size, args.min_frequency)


if __name__ == "__main__":
    main()
