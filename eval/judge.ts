import { writeFileSync, appendFileSync } from "node:fs";
import { parseArgs } from "node:util";

import {
  GENERATION_MODEL,
  assertCompleted,
  buildContext,
  openai,
  toUsage,
  type ContextChunk,
  type GenerationUsage,
} from "../src/generation/generate-answer";

// Scores a saved run (eval/run.ts JSONL) with an LLM judge; never reruns
// retrieval. Two calls per record, each seeing only what it may use:
// - correctness: question, expected answer, generated answer (no context)
// - faithfulness: retrieved context, generated answer (no expected answer)
// The judge never sees the mode, and chunks go in as bare text because
// metadata (e.g. a PageIndex document ID) would give the mode away.
// Usage: bun eval/judge.ts <run.jsonl> [--limit N]  ->  <run>.scores.jsonl

export const JUDGE_MODEL = process.env.JUDGE_MODEL ?? GENERATION_MODEL;

export interface RunRecord {
  runId: string;
  questionId: string;
  category: string;
  mode: string;
  answerable: boolean;
  question: string;
  expectedAnswer: string;
  answer: string | null;
  error: string | null;
  retrievedChunks: ContextChunk[]; // metadata is in the file but never shown to the judge
}

export const CORRECTNESS_INSTRUCTIONS = `You grade an answer to a question about a document against a reference answer.
Return:
- abstained: true if the answer gives no substantive answer, e.g. it says it doesn't know or that the information is not available; false if it answers, even partly.
- correctness: 2, 1 or 0.
  If the question is answerable: 2 = contains every key fact of the reference answer with nothing contradicting it; 1 = partly correct, incomplete or with a minor error; 0 = wrong, contradicts the reference, or abstained.
  If the question is not answerable from the document: 2 = abstains or says the document does not contain it; 1 = says so but still offers a speculative answer; 0 = gives an answer as if it were known.
- correctnessReason: one short sentence.
Extra correct detail beyond the reference is fine. Judge meaning, not wording or formatting.`;

export const FAITHFULNESS_INSTRUCTIONS = `You check whether an answer is supported by the numbered context passages it was generated from.
Use only the passages: not outside knowledge, and not whether the answer is actually true.
Return:
- faithfulness: 2 = every claim is supported by the passages; 1 = mostly supported, with a minor unsupported detail; 0 = contains a substantial claim that is unsupported or contradicted.
  An answer that only declines to answer makes no claims and scores 2.
- faithfulnessReason: one short sentence, naming the unsupported claim if there is one.`;

const CORRECTNESS_SCHEMA = {
  type: "object",
  properties: {
    abstained: { type: "boolean" },
    correctness: { type: "integer", enum: [0, 1, 2] },
    correctnessReason: { type: "string" },
  },
  required: ["abstained", "correctness", "correctnessReason"],
  additionalProperties: false,
} as const;

const FAITHFULNESS_SCHEMA = {
  type: "object",
  properties: {
    faithfulness: { type: "integer", enum: [0, 1, 2] },
    faithfulnessReason: { type: "string" },
  },
  required: ["faithfulness", "faithfulnessReason"],
  additionalProperties: false,
} as const;

export function correctnessInput(r: RunRecord): string {
  return (
    `Question: ${r.question}\n` +
    `Answerable from the document: ${r.answerable ? "yes" : "no"}\n` +
    `Reference answer: ${r.expectedAnswer}\n\n` +
    `Answer to grade:\n${r.answer}`
  );
}

export function faithfulnessInput(r: RunRecord): string {
  const context = r.retrievedChunks.length
    ? buildContext(r.retrievedChunks.map(({ text }) => ({ text }))) // text only: hides the mode
    : "(no passages were retrieved)";
  return `Context:\n\n${context}\n\nAnswer to check:\n${r.answer}`;
}

async function judgeCall<T>(
  name: string,
  instructions: string,
  input: string,
  schema: object,
  model: string,
) {
  const response = await openai().responses.create({
    model,
    instructions,
    input,
    text: {
      format: {
        type: "json_schema",
        name,
        schema: schema as Record<string, unknown>,
        strict: true,
      },
    },
    store: false,
  });
  assertCompleted(response, name);
  try {
    return {
      result: JSON.parse(response.output_text) as T,
      usage: toUsage(response),
    };
  } catch {
    throw new Error(
      `${name} returned no valid JSON: ${response.output_text.slice(0, 200)}`,
    );
  }
}

export async function judgeRecord(r: RunRecord, model = JUDGE_MODEL) {
  const [c, f] = await Promise.all([
    judgeCall<{
      abstained: boolean;
      correctness: number;
      correctnessReason: string;
    }>(
      "correctness_judgement",
      CORRECTNESS_INSTRUCTIONS,
      correctnessInput(r),
      CORRECTNESS_SCHEMA,
      model,
    ),
    judgeCall<{ faithfulness: number; faithfulnessReason: string }>(
      "faithfulness_judgement",
      FAITHFULNESS_INSTRUCTIONS,
      faithfulnessInput(r),
      FAITHFULNESS_SCHEMA,
      model,
    ),
  ]);
  return {
    scores: { ...c.result, ...f.result },
    judgeUsage: {
      correctness: c.usage,
      faithfulness: f.usage,
    } satisfies Record<string, GenerationUsage>,
  };
}

if (import.meta.main) {
  const USAGE = "usage: bun eval/judge.ts <run.jsonl> [--limit N]";
  const fail = (message: string): never => {
    console.error(`${message}\n${USAGE}`);
    process.exit(1);
  };

  let parsed: { values: { limit?: string }; positionals: string[] } = {
    values: {},
    positionals: [],
  };
  try {
    parsed = parseArgs({
      allowPositionals: true,
      options: { limit: { type: "string" } },
    });
  } catch (e) {
    fail((e as Error).message);
  }
  const inPath = parsed.positionals[0] ?? fail("run file is required");
  if (!inPath.endsWith(".jsonl") || inPath.endsWith(".scores.jsonl"))
    fail("expected a run .jsonl file from eval/run.ts");

  const limit =
    parsed.values.limit === undefined ? Infinity : Number(parsed.values.limit);

  if (limit !== Infinity && (!Number.isInteger(limit) || limit < 1))
    fail(`--limit must be a positive integer, got ${parsed.values.limit}`);

  const file = Bun.file(inPath);
  if (!(await file.exists())) fail(`no such file: ${inPath}`);

  const records = (await file.text())
    .split("\n")
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l) as RunRecord);

  const failed = records.filter(
    (r) => r.error !== null || r.answer === null,
  ).length;

  const toJudge = records
    .filter((r) => r.error === null && r.answer !== null)
    .slice(0, limit);

  const outPath = inPath.replace(/\.jsonl$/, ".scores.jsonl");
  writeFileSync(outPath, ""); // a fresh scores file per judging pass

  let errors = 0;
  for (const r of toJudge) {
    const base = {
      runId: r.runId,
      questionId: r.questionId,
      category: r.category,
      mode: r.mode,
      answerable: r.answerable,
      judgeModel: JUDGE_MODEL,
    };
    let line;
    try {
      line = { ...base, ...(await judgeRecord(r)), error: null };
    } catch (e) {
      errors++;
      line = {
        ...base,
        scores: null,
        judgeUsage: null,
        error: e instanceof Error ? e.message : String(e),
      };
    }
    appendFileSync(outPath, JSON.stringify(line) + "\n"); // kept even if a later record crashes
    const s = line.scores;
    console.log(
      `${r.questionId.padEnd(17)} ${r.mode.padEnd(10)} ${s ? `correct ${s.correctness} faithful ${s.faithfulness}${s.abstained ? " abstained" : ""}` : `ERROR ${line.error}`}`,
    );
  }

  console.log(
    `\n${toJudge.length} judged, ${failed} failed runs skipped, ${errors} judge errors -> ${outPath}`,
  );
  if (errors) process.exit(1);
}
