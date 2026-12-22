import OpenAI from "openai";
import type { Response } from "openai/resources/responses/responses";

// Shared by the vector and vectorless pipelines: it only needs text, so it
// knows nothing about Qdrant or how the context was retrieved.

export const GENERATION_MODEL = process.env.GENERATION_MODEL ?? "gpt-5.4-mini";
export const MAX_OUTPUT_TOKENS = Number(process.env.GENERATION_MAX_OUTPUT_TOKENS ?? 2048);

// Returned without calling the model when there is nothing to ground on.
export const NO_CONTEXT_ANSWER = "I don't know based on the provided context.";

// Any retrieved unit of text: a vector chunk, a page, a section. Metadata is
// optional and only used to label sources in the prompt.
export interface ContextChunk {
  text: string;
  metadata?: { documentId?: string; pageNumber?: number; [key: string]: unknown };
}

export interface GenerationUsage {
  model: string;
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
  reasoningTokens: number;
  totalTokens: number;
  requests: number;
}

export interface GeneratedAnswer {
  answer: string;
  responseId: string | null; // null when no request was made
  usage: GenerationUsage;
}

export const INSTRUCTIONS = `You answer questions using only the numbered context passages provided.
- Base every statement on the passages. Do not use outside knowledge.
- Cite the passages you used with their numbers in square brackets, e.g. [1] or [2][3].
- If the passages do not contain the answer, reply exactly: "${NO_CONTEXT_ANSWER}"
- Be concise and direct.`;

// Numbered passages, so the answer's [n] citations map back to chunks[n - 1].
export function buildContext(chunks: ContextChunk[]): string {
  return chunks
    .map((chunk, i) => {
      const { documentId, pageNumber } = chunk.metadata ?? {};
      const source = [documentId, pageNumber !== undefined && `page ${pageNumber}`]
        .filter(Boolean)
        .join(", ");
      return `[${i + 1}]${source ? ` (${source})` : ""}\n${chunk.text.trim()}`;
    })
    .join("\n\n");
}

let client: OpenAI | undefined; // created on first use: reads OPENAI_API_KEY
export const openai = () => (client ??= new OpenAI());

export const emptyUsage =(model: string): GenerationUsage => ({
  model,
  inputTokens: 0,
  cachedInputTokens: 0,
  outputTokens: 0,
  reasoningTokens: 0,
  totalTokens: 0,
  requests: 0,
});

export async function generateAnswer(
  query: string,
  chunks: ContextChunk[],
  model = GENERATION_MODEL,
): Promise<GeneratedAnswer> {
  if (!query.trim()) throw new Error("query must not be empty");
  if (chunks.length === 0) {
    return { answer: NO_CONTEXT_ANSWER, responseId: null, usage: emptyUsage(model) };
  }

  const response = await openai().responses.create({
    model,
    instructions: INSTRUCTIONS,
    input: `Context:\n\n${buildContext(chunks)}\n\nQuestion: ${query.trim()}`,
    max_output_tokens: MAX_OUTPUT_TOKENS,
    store: false, // evaluation traffic doesn't need to be kept on OpenAI's side
  });

  assertCompleted(response, "answer generation");

  return { answer: response.output_text.trim(), responseId: response.id, usage: toUsage(response) };
}

// Shared with other Responses API callers (e.g. query translation).
export function assertCompleted(response: Response, task: string) {
  // A truncated output would silently skew evaluation scores: fail loudly.
  if (response.status !== "completed") {
    const reason = response.incomplete_details?.reason ?? response.error?.message ?? "unknown";
    throw new Error(`${task} ${response.status ?? "failed"}: ${reason}`);
  }
}

export function toUsage(response: Response): GenerationUsage {
  const u = response.usage;
  return {
    model: response.model,
    inputTokens: u?.input_tokens ?? 0,
    cachedInputTokens: u?.input_tokens_details?.cached_tokens ?? 0,
    outputTokens: u?.output_tokens ?? 0,
    reasoningTokens: u?.output_tokens_details?.reasoning_tokens ?? 0,
    totalTokens: u?.total_tokens ?? 0,
    requests: 1,
  };
}
