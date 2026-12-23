import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";

import { openai } from "../generation/generate-answer";
import type { TreeNode } from "./pageindex";
import { INSTRUCTIONS, NODE_SELECTION_MODEL, buildTableOfContents, selectNodes } from "./select-nodes";

// `responses.create` is stubbed per test, so no request is sent.
process.env.OPENAI_API_KEY ||= "test-key";

const tree: TreeNode[] = [
  { title: "Abstract", node_id: "0000", start_index: 1, end_index: 2, summary: "Introduces the Transformer." },
  {
    title: "Model Architecture", node_id: "0003", start_index: 2, end_index: 6,
    nodes: [{ title: "Attention", node_id: "0004", start_index: 3, end_index: 5, summary: " Scaled dot-product. " }],
  },
];

function respond(nodeIds: string[], raw?: string) {
  return {
    id: "resp_1",
    model: "gpt-test",
    status: "completed",
    output_text: raw ?? JSON.stringify({ reason: " Attention is defined in 0004. ", nodeIds }),
    usage: { input_tokens: 120, input_tokens_details: { cached_tokens: 0 }, output_tokens: 20, output_tokens_details: { reasoning_tokens: 0 }, total_tokens: 140 },
  };
}

let create: ReturnType<typeof spyOn<any, "create">>;
beforeEach(() => {
  create = spyOn(openai().responses, "create").mockImplementation((async () => respond(["0004"])) as any);
});
afterEach(() => create.mockRestore());

describe("buildTableOfContents", () => {
  test("one indented line per node, depth-first", () => {
    expect(buildTableOfContents(tree)).toBe(
      "[0000] Abstract (pages 1-2) | Introduces the Transformer.\n" +
        "[0003] Model Architecture (pages 2-6)\n" +
        "  [0004] Attention (pages 3-5) | Scaled dot-product.",
    );
  });
});

describe("selectNodes", () => {
  test("returns the selected nodes, reason and usage", async () => {
    expect(await selectNodes(" what is attention? ", tree)).toEqual({
      nodes: [tree[1]!.nodes![0]!],
      reason: "Attention is defined in 0004.",
      invalidIds: [],
      usage: { model: "gpt-test", inputTokens: 120, cachedInputTokens: 0, outputTokens: 20, reasoningTokens: 0, totalTokens: 140, requests: 1 },
    });
  });

  test("asks for strict structured output with the table of contents", async () => {
    await selectNodes("q", tree);
    const body = create.mock.calls[0]![0] as any;
    expect(body).toMatchObject({ model: NODE_SELECTION_MODEL, instructions: INSTRUCTIONS, store: false });
    expect(body.input).toBe(`Table of contents:\n\n${buildTableOfContents(tree)}\n\nQuestion: q`);
    expect(body.text.format).toMatchObject({ type: "json_schema", strict: true });
  });

  test("validates IDs: keeps known ones once in order, reports unknown ones", async () => {
    create.mockResolvedValueOnce(respond(["0004", "9999", " 0000 ", "0004", "9999"]));
    const r = await selectNodes("q", tree);
    expect(r.nodes.map((n) => n.node_id)).toEqual(["0004", "0000"]);
    expect(r.invalidIds).toEqual(["9999"]);
  });

  test("empty tree: no model call", async () => {
    const r = await selectNodes("q", []);
    expect(r).toMatchObject({ nodes: [], invalidIds: [], usage: { requests: 0 } });
    expect(create).not.toHaveBeenCalled();
  });

  test("throws when the output is not valid JSON (e.g. a refusal)", async () => {
    create.mockResolvedValueOnce(respond([], "I can't help with that."));
    await expect(selectNodes("q", tree)).rejects.toThrow("no valid JSON");
  });

  test("throws on a truncated response", async () => {
    create.mockResolvedValueOnce({ ...respond([]), status: "incomplete", incomplete_details: { reason: "max_output_tokens" } });
    await expect(selectNodes("q", tree)).rejects.toThrow("node selection incomplete: max_output_tokens");
  });

  test("rejects an empty question without calling the model", async () => {
    await expect(selectNodes("  ", tree)).rejects.toThrow("query must not be empty");
    expect(create).not.toHaveBeenCalled();
  });
});
