import OpenAI from "openai";

export const EMBEDDING_MODEL = "text-embedding-3-small";
export const EMBEDDING_BATCH_SIZE = Number(process.env.EMBEDDING_BATCH_SIZE ?? 64);

// The API accepts at most 2048 inputs per request.
function assertBatchSize(size: number) {
  if (!Number.isInteger(size) || size < 1 || size > 2048) {
    throw new RangeError(`embedding batch size must be an integer in 1..2048, got ${size}`);
  }
}
assertBatchSize(EMBEDDING_BATCH_SIZE); // fail fast at startup on a bad env value

export interface EmbeddingUsage {
  model: string;
  promptTokens: number;
  requests: number;
}

// Reads OPENAI_API_KEY; retries 429/5xx with backoff (SDK default: 2 retries).
const openai = new OpenAI();

export async function embedTexts(texts: string[], batchSize = EMBEDDING_BATCH_SIZE) {
  assertBatchSize(batchSize);
  const vectors: number[][] = new Array(texts.length);
  const usage: EmbeddingUsage = { model: EMBEDDING_MODEL, promptTokens: 0, requests: 0 };

  for (let start = 0; start < texts.length; start += batchSize) {
    const res = await openai.embeddings.create({
      model: EMBEDDING_MODEL,
      input: texts.slice(start, start + batchSize),
    });
    // Place by `index`, not array position, so vectors always line up with inputs.
    for (const item of res.data) vectors[start + item.index] = item.embedding;
    usage.promptTokens += res.usage.prompt_tokens;
    usage.requests++;
  }

  return { vectors, usage };
}
