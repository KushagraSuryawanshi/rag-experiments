import { afterEach, beforeEach, describe, expect, mock, spyOn, test } from "bun:test";

import { openai } from "../generation/generate-answer";
import { VECTOR_SIZE, qdrant } from "../vector/qdrant";
import { INSTRUCTIONS as EVALUATOR } from "./context-evaluator";
import { INSTRUCTIONS as TRANSLATION } from "./query-translation";

// Only I/O is stubbed (embeddings, Qdrant, OpenAI responses), so the real
// advancedRetrieve and evaluateContext run. Correction queries start with
// "fix", get their own vector, and Qdrant answers that vector differently.
process.env.OPENAI_API_KEY ||= "test-key";
const vec = (v: number) => new Array(VECTOR_SIZE).fill(v);
const embedTexts = mock(async (texts: string[]) => ({
  vectors: texts.map((t) => vec(t.startsWith("fix") ? 0.2 : 0.1)),
  usage: { model: "test", promptTokens: texts.length, requests: 1 },
}));
mock.module("../vector/embed", () => ({ embedTexts }));
const { MAX_CORRECTION_ATTEMPTS, correctiveRetrieve } = await import("./corrective-retrieve");

const point = (id: string, score: number) => ({
  id, version: 1, score, payload: { documentId: "d", chunkIndex: 0, pageNumber: 1, text: id },
});
let correctionPoints: ReturnType<typeof point>[];

const usage = { input_tokens: 10, input_tokens_details: { cached_tokens: 0 }, output_tokens: 5, output_tokens_details: { reasoning_tokens: 0 }, total_tokens: 15 };
const reply = (output: unknown) => ({ id: "r", model: "gpt-test", status: "completed", output_text: typeof output === "string" ? output : JSON.stringify(output), usage });
let verdicts: { verdict: string; refinedQuery: string }[];

let create: ReturnType<typeof spyOn<any, "create">>;
let search: ReturnType<typeof spyOn<typeof qdrant, "query">>;
beforeEach(() => {
  embedTexts.mockClear();
  correctionPoints = [point("c1", 0.8)];
  create = spyOn(openai().responses, "create").mockImplementation((async (body: any) => {
    if (body.instructions === TRANSLATION) return reply({ rewrittenQuery: "rq", stepBackQuestion: "sb", subQuestions: ["s1"] });
    if (body.instructions === EVALUATOR) return reply({ reason: "r", ...verdicts.shift() });
    return reply("hyde passage");
  }) as any);
  search = spyOn(qdrant, "query").mockImplementation((async (_: string, { query }: any) => ({
    points: query[0] === 0.2 ? correctionPoints : [point("a", 0.9), point("b", 0.7)],
  })) as any);
});
afterEach(() => {
  create.mockRestore();
  search.mockRestore();
});

const evaluatorCalls = () => create.mock.calls.filter(([b]: any) => b.instructions === EVALUATOR).length;
const correctionSearches = () => search.mock.calls.filter(([, b]: any) => b.query[0] === 0.2).length;

describe("correctiveRetrieve", () => {
  test("sufficient at first: no correction", async () => {
    verdicts = [{ verdict: "sufficient", refinedQuery: "" }];
    const r = await correctiveRetrieve("q", 2);
    expect(r.chunks.map((c) => c.id)).toEqual(["a", "b"]);
    expect(r.evaluation.verdict).toBe("sufficient");
    expect(r.usage.correctionEmbedding).toEqual([]);
    expect(r.usage.evaluation).toHaveLength(1);
    expect(correctionSearches()).toBe(0);
  });

  test("one correction: plain vector search on the refined query, chunks appended", async () => {
    verdicts = [{ verdict: "insufficient", refinedQuery: "fix 1" }, { verdict: "sufficient", refinedQuery: "" }];
    const r = await correctiveRetrieve("q", 2, "d");
    expect(r.chunks.map((c) => c.id)).toEqual(["a", "b", "c1"]);
    expect(r.evaluation.verdict).toBe("sufficient");
    expect(r.searchInputs).toEqual(["q", "rq", "sb", "s1", "hyde passage", "fix 1"]);
    expect(embedTexts).toHaveBeenLastCalledWith(["fix 1"]); // no translation or HyDE rerun
    expect(create.mock.calls.filter(([b]: any) => b.instructions === TRANSLATION)).toHaveLength(1);
    expect(search.mock.calls.at(-1)![1]).toMatchObject({ limit: 2, filter: { must: [{ key: "documentId", match: { value: "d" } }] } });
  });

  test(`stops after ${MAX_CORRECTION_ATTEMPTS} corrections even if still insufficient`, async () => {
    let n = 0;
    search.mockImplementation((async (_: string, { query }: any) => ({
      points: query[0] === 0.2 ? [point(`c${++n}`, 0.8)] : [point("a", 0.9)],
    })) as any);
    verdicts = Array.from({ length: 5 }, (_, i) => ({ verdict: "insufficient", refinedQuery: `fix ${i}` }));
    const r = await correctiveRetrieve("q", 1);
    expect(correctionSearches()).toBe(MAX_CORRECTION_ATTEMPTS);
    expect(evaluatorCalls()).toBe(MAX_CORRECTION_ATTEMPTS + 1);
    expect(r.chunks.map((c) => c.id)).toEqual(["a", "c1", "c2"]);
    expect(r.evaluation.verdict).toBe("insufficient");
  });

  test("does not re-search a refined query used by an earlier correction", async () => {
    verdicts = [{ verdict: "insufficient", refinedQuery: "fix" }, { verdict: "insufficient", refinedQuery: "fix" }];
    const r = await correctiveRetrieve("q", 2);
    expect(correctionSearches()).toBe(1);
    expect(evaluatorCalls()).toBe(2);
    expect(r.searchInputs.filter((s) => s === "fix")).toHaveLength(1);
  });

  test("does not re-search a refined query that was an initial search input", async () => {
    verdicts = [{ verdict: "insufficient", refinedQuery: "rq" }];
    const r = await correctiveRetrieve("q", 2);
    expect(embedTexts).toHaveBeenCalledTimes(1); // only advancedRetrieve's batch
    expect(r.usage.correctionEmbedding).toEqual([]);
    expect(r.evaluation.verdict).toBe("insufficient");
  });

  test("stops early without re-evaluating when the correction finds nothing new", async () => {
    correctionPoints = [point("a", 0.9)];
    verdicts = [{ verdict: "insufficient", refinedQuery: "fix" }, { verdict: "sufficient", refinedQuery: "" }];
    const r = await correctiveRetrieve("q", 2);
    expect(r.chunks.map((c) => c.id)).toEqual(["a", "b"]);
    expect(evaluatorCalls()).toBe(1);
    expect(correctionSearches()).toBe(1);
  });
});
