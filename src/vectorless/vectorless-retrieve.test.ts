import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";

import { buildContext, openai } from "../generation/generate-answer";
import * as pageindex from "./pageindex";
import type { TreeNode } from "./pageindex";
import { expandPages, vectorlessRetrieve } from "./vectorless-retrieve";

// The Python adapter and the OpenAI call are stubbed; the real selectNodes runs.
process.env.OPENAI_API_KEY ||= "test-key";

const node = (node_id: string, start_index: number, end_index: number, nodes?: TreeNode[]): TreeNode => ({
  title: `Node ${node_id}`, node_id, start_index, end_index, nodes,
});
const tree = [node("0000", 1, 2), node("0003", 3, 6, [node("0004", 4, 5)])];

let selected: string[];
let structure: ReturnType<typeof spyOn<typeof pageindex, "getDocumentStructure">>;
let content: ReturnType<typeof spyOn<typeof pageindex, "getPageContent">>;
let create: ReturnType<typeof spyOn<any, "create">>;
beforeEach(() => {
  selected = ["0004", "0003"];
  structure = spyOn(pageindex, "getDocumentStructure").mockResolvedValue(tree);
  content = spyOn(pageindex, "getPageContent").mockImplementation(async (_, pages) =>
    pages.split(",").map((p) => ({ page: Number(p), text: `text of page ${p}` })),
  );
  create = spyOn(openai().responses, "create").mockImplementation((async () => ({
    id: "r", model: "gpt-test", status: "completed",
    output_text: JSON.stringify({ reason: "why", nodeIds: selected }),
    usage: { input_tokens: 100, input_tokens_details: { cached_tokens: 0 }, output_tokens: 10, output_tokens_details: { reasoning_tokens: 0 }, total_tokens: 110 },
  })) as any);
});
afterEach(() => {
  structure.mockRestore();
  content.mockRestore();
  create.mockRestore();
});

describe("expandPages", () => {
  test("expands ranges, dedupes overlaps, sorts in document order", () => {
    expect(expandPages([node("a", 4, 5), node("b", 3, 6), node("c", 1, 1)])).toEqual([1, 3, 4, 5, 6]);
  });

  test("no nodes, no pages", () => {
    expect(expandPages([])).toEqual([]);
  });
});

describe("vectorlessRetrieve", () => {
  test("returns one generateAnswer-ready chunk per unique page, plus usage and latency", async () => {
    const r = await vectorlessRetrieve("what is attention?", "doc-1");
    expect(structure).toHaveBeenCalledWith("doc-1");
    expect(content).toHaveBeenCalledTimes(1);
    expect(content).toHaveBeenCalledWith("doc-1", "3,4,5,6"); // 0004 (4-5) sits inside 0003 (3-6)
    expect(r.pages).toEqual([3, 4, 5, 6]);
    expect(r.chunks[0]).toEqual({ text: "text of page 3", metadata: { documentId: "doc-1", pageNumber: 3 } });
    expect(buildContext(r.chunks)).toStartWith("[1] (doc-1, page 3)\ntext of page 3");
    expect(r.selection.nodes.map((n) => n.node_id)).toEqual(["0004", "0003"]);
    expect(r.usage.selection).toMatchObject({ model: "gpt-test", totalTokens: 110, requests: 1 });
    for (const ms of Object.values(r.latencyMs)) expect(ms).toBeGreaterThanOrEqual(0);
    expect(r.latencyMs.total).toBeGreaterThanOrEqual(r.latencyMs.selection);
  });

  test("nothing selected: no page fetch, empty chunks", async () => {
    selected = ["9999"];
    const r = await vectorlessRetrieve("q", "doc-1");
    expect(content).not.toHaveBeenCalled();
    expect(r.chunks).toEqual([]);
    expect(r.selection.invalidIds).toEqual(["9999"]);
  });

  test("adapter errors propagate", async () => {
    structure.mockRejectedValueOnce(new Error("pageindex_read tree failed (exit 1): error: Document not found."));
    await expect(vectorlessRetrieve("q", "nope")).rejects.toThrow("Document not found");
    expect(create).not.toHaveBeenCalled();
  });
});
