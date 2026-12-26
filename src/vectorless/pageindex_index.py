# Indexes docs/attention.pdf with PageIndex in local mode (once), then prints
# the document ID and writes the tree to examples/attention-tree.json.
# Usage (from the repo root): .venv/Scripts/python src/vectorless/pageindex_index.py
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from pageindex import PageIndexClient

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")  # OPENAI_API_KEY, shared with the TS pipeline

PDF = ROOT / "docs" / "attention.pdf"
TREE_OUT = ROOT / "examples" / "attention-tree.json"
# LiteLLM name; also used for summaries unless PageIndex is told otherwise.
INDEX_MODEL = os.environ.get("PAGEINDEX_INDEX_MODEL", "gpt-6-luna")


# Shared with eval/measure_pageindex_indexing.py so both index identically.
def create_client(storage_path):
    return PageIndexClient(index_model=INDEX_MODEL, storage_path=storage_path)


def main():
    client = create_client(ROOT / ".pageindex")

    # Reuse an existing index: reindexing costs LLM calls and a new doc ID.
    existing = [
        d for d in client.list_documents(limit=10000)["documents"]
        if d["name"] == PDF.name and d["status"] == "completed"
    ]
    doc_id = existing[0]["id"] if existing else client.submit_document(str(PDF))["doc_id"]
    print(f"Document ID: {doc_id}")

    tree = client.get_document_structure(doc_id)
    TREE_OUT.parent.mkdir(exist_ok=True)
    TREE_OUT.write_text(json.dumps(tree, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    print(json.dumps(tree, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
