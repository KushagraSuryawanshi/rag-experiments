import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";

import { openai } from "../generation/generate-answer";
import { CONTEXT_EVALUATOR_MODEL, INSTRUCTIONS, evaluateContext } from "./context-evaluator";

// The real client is created, but `responses.create` is stubbed per test, so
// no request is sent. A dummy key lets the client be built without .env.
process.env.OPENAI_API_KEY ||= "test-key";
const defaultResponse = async () => respond({});

function respond(fields: Record<string, unknown>, raw?: string) {
  const output = {
    verdict: "sufficient",
    reason: "Passage 1 defines multi-head attention.",
    refinedQuery: "",
    ...fields,
  };
  return {
    id: "resp_1",
    model: "gpt-test",
    status: "completed",
    output_text: raw ?? JSON.stringify(output),
    usage: {
      input_tokens: 300,
      input_tokens_details: { cached_tokens: 0 },
      output_tokens: 40,
      output_tokens_details: { reasoning_tokens: 0 },
      total_tokens: 340,
    },
  };
}

const chunks = [{ text: "Multi-head attention runs several attention heads in parallel.", metadata: { documentId: "doc1", pageNumber: 3 } }];

let create: ReturnType<typeof spyOn<any, "create">>;
beforeEach(() => {
  create = spyOn(openai().responses, "create").mockImplementation(defaultResponse as any);
});
afterEach(() => create.mockRestore());

describe("evaluateContext", () => {
  test("sufficient: returns verdict, reason, null refinedQuery and usage", async () => {
    expect(await evaluateContext("  what is multi-head attention? ", chunks)).toEqual({
      verdict: "sufficient",
      reason: "Passage 1 defines multi-head attention.",
      refinedQuery: null,
      usage: {
        model: "gpt-test",
        inputTokens: 300,
        cachedInputTokens: 0,
        outputTokens: 40,
        reasoningTokens: 0,
        totalTokens: 340,
        requests: 1,
      },
    });
  });

  test("insufficient: returns the refined query", async () => {
    create.mockResolvedValueOnce(respond({ verdict: "insufficient", reason: "No head count.", refinedQuery: " number of attention heads in the Transformer " }));
    const r = await evaluateContext("how many heads?", chunks);
    expect(r.verdict).toBe("insufficient");
    expect(r.refinedQuery).toBe("number of attention heads in the Transformer");
  });

  test("insufficient with a blank refined query falls back to the question", async () => {
    create.mockResolvedValueOnce(respond({ verdict: "insufficient", refinedQuery: "  " }));
    expect((await evaluateContext("how many heads?", chunks)).refinedQuery).toBe("how many heads?");
  });

  test("asks for strict structured output with numbered context", async () => {
    await evaluateContext("q", chunks);
    const body = create.mock.calls[0]![0] as any;
    expect(body).toMatchObject({ model: CONTEXT_EVALUATOR_MODEL, instructions: INSTRUCTIONS, store: false });
    expect(body.input).toBe(`Context:\n\n[1] (doc1, page 3)\n${chunks[0]!.text}\n\nQuestion: q`);
    expect(body.text.format).toMatchObject({ type: "json_schema", strict: true });
  });

  test("no chunks: insufficient without calling the model", async () => {
    const r = await evaluateContext("q", []);
    expect(r).toMatchObject({ verdict: "insufficient", refinedQuery: "q", usage: { requests: 0, totalTokens: 0 } });
    expect(create).not.toHaveBeenCalled();
  });

  test("throws when the output is not valid JSON (e.g. a refusal)", async () => {
    create.mockResolvedValueOnce(respond({}, "I can't help with that."));
    await expect(evaluateContext("q", chunks)).rejects.toThrow("no valid JSON");
  });

  test("throws on a truncated response", async () => {
    create.mockResolvedValueOnce({ ...respond({}), status: "incomplete", incomplete_details: { reason: "max_output_tokens" } });
    await expect(evaluateContext("q", chunks)).rejects.toThrow("context evaluation incomplete: max_output_tokens");
  });

  test("rejects an empty question without calling the model", async () => {
    await expect(evaluateContext("   ", chunks)).rejects.toThrow("query must not be empty");
    expect(create).not.toHaveBeenCalled();
  });
});
