import { embedTexts, type EmbeddingUsage } from "../vector/embed";
import {
  DEFAULT_TOP_K,
  searchByVector,
  type RetrievedChunk,
} from "../vector/retrieve";
import { advancedRetrieve, type FusedChunk } from "./advanced-retrieve";
import { evaluateContext, type ContextEvaluation } from "./context-evaluator";

export const MAX_CORRECTION_ATTEMPTS = 2;

// Initial chunks come from advancedRetrieve (FusedChunk), corrections from a
// plain vector search (RetrievedChunk).
export type CorrectiveChunk = FusedChunk | RetrievedChunk;

// advancedRetrieve -> evaluate -> while insufficient (max 2): one plain vector
// search on the refined query, add new chunks, re-evaluate. Corrections skip
// translation and HyDE to keep each retry to one embedding + one search.
export async function correctiveRetrieve(
  query: string,
  topK = DEFAULT_TOP_K,
  documentId?: string,
) {
  const initial = await advancedRetrieve(query, topK, documentId);
  let chunks: CorrectiveChunk[] = initial.chunks;
  const evaluations: ContextEvaluation[] = [
    await evaluateContext(query, chunks),
  ];
  const correctionEmbedding: EmbeddingUsage[] = [];
  const searchInputs = [...initial.searchInputs]; // grows with each correction query

  for (let attempt = 0; attempt < MAX_CORRECTION_ATTEMPTS; attempt++) {
    const { verdict, refinedQuery } = evaluations.at(-1)!;
    if (verdict === "sufficient") break;
    // Already searched (initially or in a prior correction): same results, so stop.
    if (searchInputs.includes(refinedQuery!)) break; // non-null when insufficient
    searchInputs.push(refinedQuery!);

    const { vectors, usage } = await embedTexts([refinedQuery!]);
    correctionEmbedding.push(usage);

    const seen = new Set(chunks.map((c) => c.id));
    const fresh = (await searchByVector(vectors[0]!, topK, documentId)).filter(
      (c) => !seen.has(c.id),
    );
    if (fresh.length === 0) break; // same context would get the same verdict: save the LLM call

    // Keep earlier chunks: a correction adds the missing piece, it doesn't replace what was found.
    chunks = [...chunks, ...fresh];
    evaluations.push(await evaluateContext(query, chunks));
  }

  return {
    chunks,
    evaluation: evaluations.at(-1)!, // final verdict
    evaluations, // one per evaluation; evaluations[i].refinedQuery drove correction i + 1
    searchInputs: searchInputs,
    usage: {
      ...initial.usage,
      correctionEmbedding,
      evaluation: evaluations.map((e) => e.usage),
    },
  };
}
