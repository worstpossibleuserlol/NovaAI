# Contributing to Nova AI

Thanks for helping improve Nova AI.

## Before opening a pull request

1. Open an issue for substantial changes so the design can be discussed.
2. Keep model configuration, parameter-count tests, documentation and scripts consistent.
3. Add or update tests for code changes.
4. Run local checks:

    pip install -e ".[dev]"
    pytest
    ruff check nova tests scripts
    python -m nova.config --config configs/nova-0.8b.json

5. Do not commit datasets, trained weights, API tokens, private data or large GGUF files.
6. Add attribution and preserve licenses if third-party source code is incorporated.

## Model and data changes

Changes to tokenizer vocabulary, chat markers, architecture dimensions or dataset formatting can make existing checkpoints incompatible. Explain migrations and update parameter-count and smoke tests. Never claim a model is trained or benchmarked unless the run and evaluation can be reproduced.

## Pull request checklist

- [ ] Scope and motivation are explained.
- [ ] Tests added or updated.
- [ ] Documentation updated.
- [ ] No secrets, private data or unauthorized datasets included.
- [ ] Third-party licensing and attribution checked.
