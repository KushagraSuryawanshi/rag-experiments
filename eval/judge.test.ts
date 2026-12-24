import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";

import { openai } from "../src/generation/generate-answer";
import {
  CORRECTNESS_INSTRUCTIONS,
  FAITHFULNESS_INSTRUCTIONS,
  correctnessInput,
  faithfulnessInput,
  judgeRecord,
  type RunRecord,
} from "./judge";

// `responses.create` is stubbed, so no request is sent.
process.env.OPENAI_API_KEY ||= "test-key";

const record = {
  runId: "run-1",
  questionId: "direct-01",
  category: "direct",
  mode: "vectorless",
  answerable: true,
  question: "How many encoder layers?",
  expectedAnswer: "6 identical layers.",
  answer: "6 layers [1].",
  error: null,
  retrievedChunks: [{ text: "The encoder is composed of a stack of N = 6 identical layers.", metadata: { documentId: "pi-abc123", pageNumber: 3 } }],
} as RunRecord;

const usage = { input_tokens: 50, input_tokens_details: { cached_tokens: 0 }, output_tokens: 10, output_tokens_details: { reasoning_tokens: 0 }, total_tokens: 60 };
const reply = (output: unknown) => ({ id: "r", model: "judge-test", status: "completed", output_text: typeof output === "string" ? output : JSON.stringify(output), usage });

let create: ReturnType<typeof spyOn<any, "create">>;
beforeEach(() => {
  create = spyOn(openai().responses, "create").mockImplementation((async (body: any) =>
    body.instructions === CORRECTNESS_INSTRUCTIONS
      ? reply({ abstained: false, correctness: 2, correctnessReason: "Matches." })
      : reply({ faithfulness: 2, faithfulnessReason: "Supported by [1]." })) as any);
});
afterEach(() => create.mockRestore());

describe("judge inputs", () => {
  test("never reveal the mode or chunk metadata", () => {
    for (const input of [correctnessInput(record), faithfulnessInput(record)]) {
      expect(input).not.toContain("vectorless");
      expect(input).not.toContain("pi-abc123");
      expect(input).not.toContain("page 3");
    }
  });

  test("faithfulness sees the context but not the expected answer", () => {
    const input = faithfulnessInput(record);
    expect(input).toContain("[1]\nThe encoder is composed of a stack of N = 6 identical layers.");
    expect(input).not.toContain("Reference answer");
  });

  test("correctness sees the expected answer but not the context", () => {
    const input = correctnessInput(record);
    expect(input).toContain("Reference answer: 6 identical layers.");
    expect(input).toContain("Answerable from the document: yes");
    expect(input).not.toContain("stack of N = 6");
  });

  test("empty retrieval is stated, not left blank", () => {
    expect(faithfulnessInput({ ...record, retrievedChunks: [] })).toContain("(no passages were retrieved)");
  });
});

describe("judgeRecord", () => {
  test("merges both judgements and keeps their token usage separate", async () => {
    const r = await judgeRecord(record, "judge-test");
    expect(r.scores).toEqual({ abstained: false, correctness: 2, correctnessReason: "Matches.", faithfulness: 2, faithfulnessReason: "Supported by [1]." });
    expect(r.judgeUsage.correctness).toMatchObject({ model: "judge-test", totalTokens: 60, requests: 1 });
    expect(r.judgeUsage.faithfulness).toMatchObject({ totalTokens: 60 });
    const bodies = create.mock.calls.map(([b]: any) => b);
    expect(bodies.map((b: any) => b.instructions).sort()).toEqual([CORRECTNESS_INSTRUCTIONS, FAITHFULNESS_INSTRUCTIONS].sort());
    for (const b of bodies) expect(b.text.format).toMatchObject({ type: "json_schema", strict: true });
  });

  test("throws on a non-JSON judge reply", async () => {
    create.mockImplementation((async () => reply("I can't grade that.")) as any);
    await expect(judgeRecord(record)).rejects.toThrow("no valid JSON");
  });
});
