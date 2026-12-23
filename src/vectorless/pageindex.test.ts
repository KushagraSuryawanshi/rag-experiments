import { describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { join } from "node:path";

import { PAGEINDEX_PYTHON, getDocumentStructure, getPageContent } from "./pageindex";

// Runs the real Python CLI against the local (gitignored) .pageindex/ store,
// so it skips on machines without the venv or the indexed attention.pdf.
const DOC_ID = "pi-20ba102af8ca4b2f9837825185e1a43d";
const ready =
  existsSync(PAGEINDEX_PYTHON) &&
  existsSync(join(import.meta.dir, "..", "..", ".pageindex", "docs"));

describe.skipIf(!ready)("pageindex adapter", () => {
  test("getDocumentStructure returns the tree", async () => {
    const tree = await getDocumentStructure(DOC_ID);
    expect(tree[0]).toMatchObject({ title: "Abstract", start_index: 1 });
  });

  test("getPageContent returns the requested pages", async () => {
    const pages = await getPageContent(DOC_ID, "5-7");
    expect(pages.map((p) => p.page)).toEqual([5, 6, 7]);
    expect(pages[0]!.text.length).toBeGreaterThan(0);
  });

  test("a CLI error rejects with its stderr and exit code", async () => {
    await expect(getDocumentStructure("nope")).rejects.toThrow(
      /pageindex_read tree failed \(exit 1\): error: .*Document not found/,
    );
  });
});
