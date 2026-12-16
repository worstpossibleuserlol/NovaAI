import pytest

from nova.gguf_runtime import build_command


def test_chat_command_uses_pretrained_08b_q4_model():
    assert build_command("chat", "/usr/bin/llama-cli", threads=4) == [
        "/usr/bin/llama-cli",
        "-hf",
        "ggml-org/Qwen3.5-0.8B-GGUF:Q4_0",
        "-c",
        "4096",
        "-t",
        "4",
        "-cnv",
    ]


def test_server_command_binds_to_localhost_by_default():
    assert build_command("server", "llama-server") == [
        "llama-server",
        "-hf",
        "ggml-org/Qwen3.5-0.8B-GGUF:Q4_0",
        "-c",
        "4096",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
    ]


def test_server_command_accepts_custom_quant_and_port():
    command = build_command(
        "server",
        "llama-server",
        quantization="Q8_0",
        host="127.0.0.1",
        port=9090,
    )
    assert "ggml-org/Qwen3.5-0.8B-GGUF:Q8_0" in command
    assert command[-2:] == ["--port", "9090"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "other"}, "mode"),
        ({"quantization": "Q4_K_M"}, "quantization"),
        ({"context_size": 128}, "context_size"),
        ({"threads": 0}, "threads"),
        ({"mode": "server", "port": 70000}, "port"),
        ({"mode": "server", "host": " "}, "host"),
        ({"model_repo": "owner/model:Q4_0"}, "model_repo"),
    ],
)
def test_invalid_command_options_are_rejected(kwargs, message):
    options = {"mode": "chat", "executable": "llama-cli"}
    options.update(kwargs)
    with pytest.raises(ValueError, match=message):
        build_command(**options)
