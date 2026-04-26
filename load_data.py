"""Load scraped chunks into the ChromaDB vector store.

Run:  python load_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import vector_store

DATA_PATH = Path("data/scraped.jsonl")
BATCH_SIZE = 64


def main() -> None:
    if not DATA_PATH.exists():
        print(f"ERROR: {DATA_PATH} not found. Run `python scraper.py` first.")
        sys.exit(1)

    batch: list[dict] = []
    total = 0
    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            batch.append(json.loads(line))
            if len(batch) >= BATCH_SIZE:
                vector_store.add_documents(batch)
                total += len(batch)
                print(f"  ingested {total} chunks…")
                batch = []
    if batch:
        vector_store.add_documents(batch)
        total += len(batch)

    print(f"\nDone. Collection now holds {vector_store.count()} documents (added {total} this run).")


if __name__ == "__main__":
    main()
