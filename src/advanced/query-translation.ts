import {
  GENERATION_MODEL,
  assertCompleted,
  openai,
  toUsage,
  type GenerationUsage,
} from "../generation/generate-answer";

// Turns one user question into several search-friendly queries. Independent
// of the retriever: each output is plain text to feed to retrieve() or a
// vectorless retriever, so evaluation can compare strategies on equal terms.

export const QUERY_TRANSLATION_MODEL =
  process.env.QUERY_TRANSLATION_MODEL ?? GENERATION_MODEL;
export const MAX_SUBQUESTIONS = 4;

export interface TranslatedQuery {
  original: string;
  rewrittenQuery: string; // clearer, self-contained, keyword-rich version
  stepBackQuestion: string; // broader question about the underlying concept
  subQuestions: string[]; // simpler questions that together answer the original
  usage: GenerationUsage;
}

export const INSTRUCTIONS = `You prepare a user's question for searching a document collection.
Return:
- rewrittenQuery: the same question made clear and self-contained, with explicit key terms, fixed typos and no filler. Keep its meaning; do not answer it.
- stepBackQuestion: one broader question about the general concept or principle behind the question, whose answer gives useful background.
- subQuestions: 1 to ${MAX_SUBQUESTIONS} simpler, self-contained questions that together cover everything needed to answer the original. Use 1 if the question is already simple.
Use only what the question says; do not add facts or assumptions.`;

// Structured Outputs: the model must return exactly this shape.
const SCHEMA = {
  type: "object",
  properties: {
    rewrittenQuery: { type: "string" },
    stepBackQuestion: { type: "string" },
    subQuestions: { type: "array", items: { type: "string" } },
  },
  required: ["rewrittenQuery", "stepBackQuestion", "subQuestions"],
  additionalProperties: false,
} as const;

export async function translateQuery(
  query: string,
  model = QUERY_TRANSLATION_MODEL,
): Promise<TranslatedQuery> {
  const original = query.trim();
  if (!original) throw new Error("query must not be empty");

  const response = await openai().responses.create({
    model,
    instructions: INSTRUCTIONS,
    input: original,
    text: {
      format: {
        type: "json_schema",
        name: "query_translation",
        schema: SCHEMA,
        strict: true,
      },
    },
    store: false,
  });
  assertCompleted(response, "query translation");

  let parsed: {
    rewrittenQuery: string;
    stepBackQuestion: string;
    subQuestions: string[];
  };
  try {
    parsed = JSON.parse(response.output_text);
  } catch {
    // e.g. the model refused, so there is no JSON to read.
    throw new Error(
      `query translation returned no valid JSON: ${response.output_text.slice(0, 200)}`,
    );
  }

  // Fall back to the original rather than searching with an empty string.
  const rewrittenQuery = parsed.rewrittenQuery.trim() || original;
  const stepBackQuestion = parsed.stepBackQuestion.trim() || original;
  const subQuestions = [
    ...new Set(parsed.subQuestions.map((q) => q.trim()).filter(Boolean)),
  ].slice(0, MAX_SUBQUESTIONS);

  return {
    original,
    rewrittenQuery,
    stepBackQuestion,
    subQuestions: subQuestions.length ? subQuestions : [rewrittenQuery],
    usage: toUsage(response),
  };
}
