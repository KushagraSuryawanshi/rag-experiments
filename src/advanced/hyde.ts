import {
  GENERATION_MODEL,
  assertCompleted,
  openai,
  toUsage,
  type GenerationUsage,
} from "../generation/generate-answer";

// HyDE (Hypothetical Document Embeddings): instead of embedding the short
// question, embed a passage that looks like the answer. It may sit closer to
// real answer chunks in vector space. The passage may contain wrong facts;
// that's fine, it is only used for searching, never shown as an answer.

export const HYDE_MODEL = process.env.HYDE_MODEL ?? GENERATION_MODEL;
export const HYDE_MAX_OUTPUT_TOKENS = 512;

export interface HypotheticalDocument {
  query: string;
  text: string;
  usage: GenerationUsage;
}

export const INSTRUCTIONS = `Write a short passage (about 100-150 words) that directly answers the user's question, as it would appear in a technical document or paper on the topic.
- Write in a factual, expository style using the terminology such a document would use.
- State the answer plainly: no hedging, no disclaimers, no mention of the question.
- Plain prose only: no title, headings, lists or markdown.`;

export async function generateHypotheticalDocument(
  query: string,
  model = HYDE_MODEL,
): Promise<HypotheticalDocument> {
  const trimmed = query.trim();
  if (!trimmed) throw new Error("query must not be empty");

  const response = await openai().responses.create({
    model,
    instructions: INSTRUCTIONS,
    input: trimmed,
    max_output_tokens: HYDE_MAX_OUTPUT_TOKENS,
    store: false,
  });
  assertCompleted(response, "HyDE generation");

  const text = response.output_text.trim();
  if (!text) throw new Error("HyDE generation returned an empty document");

  return { query: trimmed, text, usage: toUsage(response) };
}
