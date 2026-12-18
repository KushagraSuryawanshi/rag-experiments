import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";

import { openai } from "../generation/generate-answer";
import { INSTRUCTIONS, MAX_SUBQUESTIONS, QUERY_TRANSLATION_MODEL, translateQuery } from "./query-translation";

// The real client is created, but `responses.create` is stubbed per test, so
// no request is sent. A dummy key lets the client be built without .env.
process.env.OPENAI_API_KEY ||= "test-key";
const defaultResponse = async () => respond({});

function respond(fields: Record<string, unknown>, raw?: string) {
  const output = {
    rewrittenQuery: "How does multi-head attention work in the Transformer?",
    stepBackQuestion: "What is the attention mechanism in neural networks?",
    subQuestions: ["What is scaled dot-product attention?", "Why use multiple attention heads?"],
    ...fields,
  };
  return {
    id: "resp_1",
    model: "gpt-test",
    status: "completed",
    output_text: raw ?? JSON.stringify(output),
    usage: {
      input_tokens: 200,
      input_tokens_details: { cached_tokens: 0 },
      output_tokens: 60,
      output_tokens_details: { reasoning_tokens: 0 },
      total_tokens: 260,
    },
  };
}

let create: ReturnType<typeof spyOn<any, "create">>;
beforeEach(() => {
  create = spyOn(openai().responses, "create").mockImplementation(defaultResponse as any);
});
afterEach(() => create.mockRestore());

describe("translateQuery", () => {
  test("returns rewritten, step-back and sub-questions with usage", async () => {
    expect(await translateQuery("  how multihead attn works?? ")).toEqual({
      original: "how multihead attn works??",
      rewrittenQuery: "How does multi-head attention work in the Transformer?",
      stepBackQuestion: "What is the attention mechanism in neural networks?",
      subQuestions: ["What is scaled dot-product attention?", "Why use multiple attention heads?"],
      usage: {
        model: "gpt-test",
        inputTokens: 200,
        cachedInputTokens: 0,
        outputTokens: 60,
        reasoningTokens: 0,
        totalTokens: 260,
        requests: 1,
      },
    });
  });

  test("asks for strict structured output with the instructions", async () => {
    await translateQuery("q");
    const body = create.mock.calls[0]![0] as any;
    expect(body).toMatchObject({ model: QUERY_TRANSLATION_MODEL, instructions: INSTRUCTIONS, input: "q", store: false });
    expect(body.text.format).toMatchObject({ type: "json_schema", strict: true });
  });

  test("cleans sub-questions: trims, drops blanks and duplicates, caps the count", async () => {
    const many = [" a ", "", "a", "b", "c", "d", "e"];
    create.mockResolvedValueOnce(respond({ subQuestions: many }));
    const { subQuestions } = await translateQuery("q");
    expect(subQuestions).toEqual(["a", "b", "c", "d"]);
    expect(subQuestions.length).toBe(MAX_SUBQUESTIONS);
  });

  test("falls back to the original when fields come back empty", async () => {
    create.mockResolvedValueOnce(respond({ rewrittenQuery: " ", stepBackQuestion: "", subQuestions: [] }));
    const r = await translateQuery("what is attention");
    expect(r.rewrittenQuery).toBe("what is attention");
    expect(r.stepBackQuestion).toBe("what is attention");
    expect(r.subQuestions).toEqual(["what is attention"]);
  });

  test("throws when the output is not valid JSON (e.g. a refusal)", async () => {
    create.mockResolvedValueOnce(respond({}, "I can't help with that."));
    await expect(translateQuery("q")).rejects.toThrow("no valid JSON");
  });

  test("throws on a truncated response", async () => {
    create.mockResolvedValueOnce({ ...respond({}), status: "incomplete", incomplete_details: { reason: "max_output_tokens" } });
    await expect(translateQuery("q")).rejects.toThrow("query translation incomplete: max_output_tokens");
  });

  test("rejects an empty query without calling the model", async () => {
    await expect(translateQuery("   ")).rejects.toThrow("query must not be empty");
    expect(create).not.toHaveBeenCalled();
  });
});
