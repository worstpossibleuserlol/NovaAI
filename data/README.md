# Data directory

Keep raw and processed corpora out of Git by default. The root .gitignore ignores data/raw/ and data/processed/.

Expected layout:

    data/
    ├── raw/
    │   ├── train.jsonl
    │   └── validation.jsonl
    └── processed/
        ├── train.bin
        └── validation.bin

Nova does not ship a training dataset. Use only sources you are authorized to download, process and train on. Preserve source licenses and attribution, filter personal or sensitive information, deduplicate repeated documents, and keep validation/test data separate from training. Maintain a local source manifest with source, version, date, license and cleaning steps.
