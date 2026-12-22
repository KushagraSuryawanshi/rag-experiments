import {
  GENERATION_MODEL,
  assertCompleted,
  buildContext,
  emptyUsage,
  openai,
  toUsage,
  type ContextChunk,
  type GenerationUsage,
} from "../generation/generate-answer";

// Judges whether retrieved chunks can answer the question before generation.
// When they can't, it suggests a better search query so the caller can
// re-retrieve (corrective-RAG style). The retry loop is left to the caller.

export const CONTEXT_EVALUATOR_MODEL =
  process.env.CONTEXT_EVALUATOR_MODEL ?? GENERATION_MODEL;

export type ContextVerdict = "sufficient" | "insufficient";

export interface ContextEvaluation {
  verdict: ContextVerdict;
  reason: string; // short justification for the verdict
  refinedQuery: string | null; // better search query when insufficient, else null
  usage: GenerationUsage;
}

export const INSTRUCTIONS = `You check whether numbered context passages contain enough information to fully answer a question.
Return:
- verdict: "sufficient" if the passages alone fully answer the question, otherwise "insufficient" (including when they only partly answer it).
- reason: one sentence explaining the verdict, naming what is missing if insufficient.
- refinedQuery: if insufficient, one self-contained search query targeting the missing information; if sufficient, an empty string.
Judge only from the passages; do not use outside knowledge and do not answer the question.`;

// Structured Outputs: the model must return exactly this shape.
const SCHEMA = {
  type: "object",
  properties: {
    verdict: { type: "string", enum: ["sufficient", "insufficient"] },
    reason: { type: "string" },
    refinedQuery: { type: "string" }, // strict mode needs every field: "" stands for none
  },
  required: ["verdict", "reason", "refinedQuery"],
  additionalProperties: false,
} as const;

export async function evaluateContext(
  question: string,
  chunks: ContextChunk[],
  model = CONTEXT_EVALUATOR_MODEL,
): Promise<ContextEvaluation> {
  const original = question.trim();
  if (!original) throw new Error("query must not be empty");
  if (chunks.length === 0) {
    return {
      verdict: "insufficient",
      reason: "No context was retrieved.",
      refinedQuery: original,
      usage: emptyUsage(model),
    };
  }

  const response = await openai().responses.create({
    model,
    instructions: INSTRUCTIONS,
    input: `Context:\n\n${buildContext(chunks)}\n\nQuestion: ${original}`,
    text: {
      format: {
        type: "json_schema",
        name: "context_evaluation",
        schema: SCHEMA,
        strict: true,
      },
    },
    store: false,
  });
  assertCompleted(response, "context evaluation");

  let parsed: { verdict: ContextVerdict; reason: string; refinedQuery: string };
  try {
    parsed = JSON.parse(response.output_text);
  } catch {
    // e.g. the model refused, so there is no JSON to read.
    throw new Error(
      `context evaluation returned no valid JSON: ${response.output_text.slice(0, 200)}`,
    );
  }

  const sufficient = parsed.verdict === "sufficient";
  return {
    verdict: parsed.verdict,
    reason: parsed.reason.trim(),
    // Never hand back an empty query to search with.
    refinedQuery: sufficient ? null : parsed.refinedQuery.trim() || original,
    usage: toUsage(response),
  };
}
