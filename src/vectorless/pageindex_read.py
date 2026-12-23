# Reads an indexed document from the local .pageindex/ store. JSON on stdout,
# errors on stderr with exit status 1 (2 for bad usage, from argparse).
# Usage (from the repo root):
#   .venv/Scripts/python src/vectorless/pageindex_read.py tree <documentId>
#   .venv/Scripts/python src/vectorless/pageindex_read.py pages <documentId> 5-7
import argparse
import json
import sys
from pathlib import Path

from pageindex import PageIndexClient

ROOT = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser(description="Read a PageIndex document from .pageindex/")
commands = parser.add_subparsers(dest="command", required=True)
commands.add_parser("tree", help="print the document tree").add_argument("doc_id")
pages = commands.add_parser("pages", help="print page text, e.g. 5-7, 3,8 or 12")
pages.add_argument("doc_id")
pages.add_argument("pages")

args = parser.parse_args()

try:
    # Reading needs no model calls, so no API key or index model is required.
    client = PageIndexClient(storage_path=ROOT / ".pageindex")
    if args.command == "tree":
        result = client.get_document_structure(args.doc_id)
    else:
        result = client.get_page_content(args.doc_id, args.pages)
except Exception as e:  # unknown doc ID, bad page range, document not ready...
    print(f"error: {e}", file=sys.stderr)
    sys.exit(1)

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
print(json.dumps(result, indent=2, ensure_ascii=False))
