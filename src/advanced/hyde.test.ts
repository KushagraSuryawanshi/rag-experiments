import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";

import { openai } from "../generation/generate-answer";
import {
  HYDE_MAX_OUTPUT_TOKENS,
  HYDE_MODEL,
  INSTRUCTIONS,
  generateHypotheticalDocument,
} from "./hyde";

// The real client is created, but `responses.create` is stubbed per test, so
// no request is sent. A dummy key lets the client be built without .env.
process.env.OPENAI_API_KEY ||= "test-key";

function respond(text: string, status = "completed") {
  return {
    id: "resp_1",
    model: "gpt-test",
    status,
    output_text: text,
    incomplete_details:
      status === "incomplete" ? { reason: "max_output_tokens" } : null,
    usage: {
      input_tokens: 80,
      input_tokens_details: { cached_tokens: 0 },
      output_tokens: 150,
      output_tokens_details: { reasoning_tokens: 0 },
      total_tokens: 230,
    },
  };
}

let create: ReturnType<typeof spyOn<any, "create">>;
beforeEach(() => {
  create = spyOn(openai().responses, "create").mockImplementation(
    (async () => respond("  Multi-head attention projects queries... \n")) as any,
  );
});
afterEach(() => create.mockRestore());

describe("generateHypotheticalDocument", () => {
  test("returns the trimmed document text and token usage", async () => {
    expect(await generateHypotheticalDocument(" what is attention? ")).toEqual({
      query: "what is attention?",
      text: "Multi-head attention projects queries...",
      usage: {
        model: "gpt-test",
        inputTokens: 80,
        cachedInputTokens: 0,
        outputTokens: 150,
        reasoningTokens: 0,
        totalTokens: 230,
        requests: 1,
      },
    });
  });

  test("sends the instructions, query and output cap", async () => {
    await generateHypotheticalDocument("what is attention?");
    expect(create.mock.calls[0]![0]).toMatchObject({
      model: HYDE_MODEL,
      instructions: INSTRUCTIONS,
      input: "what is attention?",
      max_output_tokens: HYDE_MAX_OUTPUT_TOKENS,
      store: false,
    });
  });

  test("uses a custom model when given", async () => {
    await generateHypotheticalDocument("q", "gpt-other");
    expect((create.mock.calls[0]![0] as any).model).toBe("gpt-other");
  });

  test("throws on an empty document", async () => {
    create.mockResolvedValueOnce(respond("   ") as any);
    await expect(generateHypotheticalDocument("q")).rejects.toThrow(
      "empty document",
    );
  });

  test("throws on a truncated response", async () => {
    create.mockResolvedValueOnce(respond("partial", "incomplete") as any);
    await expect(generateHypotheticalDocument("q")).rejects.toThrow(
      "HyDE generation incomplete: max_output_tokens",
    );
  });

  test("rejects an empty query without calling the model", async () => {
    await expect(generateHypotheticalDocument("  ")).rejects.toThrow(
      "query must not be empty",
    );
    expect(create).not.toHaveBeenCalled();
  });
});
