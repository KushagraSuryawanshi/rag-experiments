import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";

import { GENERATION_MODEL, INSTRUCTIONS, NO_CONTEXT_ANSWER, buildContext, generateAnswer, openai } from "./generate-answer";

// The real client is created, but `responses.create` is stubbed per test, so
// no request is sent. A dummy key lets the client be built without .env.
process.env.OPENAI_API_KEY ||= "test-key";
const defaultResponse = async () => completed("Multi-head attention runs heads in parallel [1].");

function completed(text: string) {
  return {
    id: "resp_123",
    model: "gpt-test-2026",
    status: "completed",
    output_text: `  ${text}\n`,
    usage: {
      input_tokens: 500,
      input_tokens_details: { cached_tokens: 100 },
      output_tokens: 40,
      output_tokens_details: { reasoning_tokens: 10 },
      total_tokens: 540,
    },
  };
}

const chunks = [
  { text: "Multi-head attention runs several attention layers in parallel.", metadata: { documentId: "doc-1", pageNumber: 4 } },
  { text: "  The encoder has six layers.  ", metadata: { documentId: "doc-1", pageNumber: 3, chunkIndex: 9 } },
];

let create: ReturnType<typeof spyOn<any, "create">>;
beforeEach(() => {
  create = spyOn(openai().responses, "create").mockImplementation(defaultResponse as any);
});
afterEach(() => create.mockRestore());

describe("buildContext", () => {
  test("numbers passages and labels their source", () => {
    expect(buildContext(chunks)).toBe(
      "[1] (doc-1, page 4)\nMulti-head attention runs several attention layers in parallel.\n\n" +
        "[2] (doc-1, page 3)\nThe encoder has six layers.",
    );
  });

  test("works for plain text with no metadata (e.g. vectorless retrieval)", () => {
    expect(buildContext([{ text: "a page" }, { text: "b", metadata: { pageNumber: 0 } }])).toBe(
      "[1]\na page\n\n[2] (page 0)\nb",
    );
  });
});

describe("generateAnswer", () => {
  test("returns the trimmed answer, response id and token usage", async () => {
    expect(await generateAnswer("What is multi-head attention?", chunks)).toEqual({
      answer: "Multi-head attention runs heads in parallel [1].",
      responseId: "resp_123",
      usage: {
        model: "gpt-test-2026",
        inputTokens: 500,
        cachedInputTokens: 100,
        outputTokens: 40,
        reasoningTokens: 10,
        totalTokens: 540,
        requests: 1,
      },
    });
  });

  test("sends grounding instructions, the context and the question", async () => {
    await generateAnswer("  What is multi-head attention? ", chunks);
    const body = create.mock.calls[0]![0] as any;
    expect(body).toMatchObject({ model: GENERATION_MODEL, instructions: INSTRUCTIONS, store: false });
    expect(body.input).toBe(`Context:\n\n${buildContext(chunks)}\n\nQuestion: What is multi-head attention?`);
  });

  test("uses a custom model when given", async () => {
    await generateAnswer("q", chunks, "gpt-other");
    expect((create.mock.calls[0]![0] as any).model).toBe("gpt-other");
  });

  test("with no chunks, answers 'I don't know' without calling the model", async () => {
    const result = await generateAnswer("q", []);
    expect(result.answer).toBe(NO_CONTEXT_ANSWER);
    expect(result.responseId).toBeNull();
    expect(result.usage.requests).toBe(0);
    expect(create).not.toHaveBeenCalled();
  });

  test("throws on a truncated response instead of returning a partial answer", async () => {
    create.mockResolvedValueOnce({
      ...completed("partial"),
      status: "incomplete",
      incomplete_details: { reason: "max_output_tokens" },
    });
    await expect(generateAnswer("q", chunks)).rejects.toThrow("incomplete: max_output_tokens");
  });

  test("rejects an empty query without calling the model", async () => {
    await expect(generateAnswer("  ", chunks)).rejects.toThrow("query must not be empty");
    expect(create).not.toHaveBeenCalled();
  });
});
