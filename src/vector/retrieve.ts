import { embedTexts, type EmbeddingUsage } from "./embed";
import { COLLECTION_NAME, VECTOR_SIZE, qdrant, type ChunkPayload } from "./qdrant";

export const DEFAULT_TOP_K = 5;

export interface RetrievedChunk {
  id: string;
  score: number; // cosine similarity: higher is closer
  text: string;
  metadata: Omit<ChunkPayload, "text">; // documentId, chunkIndex, pageNumber
}

// Embeds the query with the indexing model and returns the topK closest
// chunks, best first, with the embedding call's usage. Pass documentId to
// search only that document.
export async function retrieve(
  query: string,
  topK = DEFAULT_TOP_K,
  documentId?: string,
): Promise<{ chunks: RetrievedChunk[]; usage: EmbeddingUsage }> {
  if (!query.trim()) throw new Error("query must not be empty");
  assertTopK(topK); // before embedding, so a bad topK costs nothing
  const { vectors, usage } = await embedTexts([query]);
  return { chunks: await searchByVector(vectors[0]!, topK, documentId), usage };
}

// The Qdrant half of retrieve(), for callers that embed their own queries.
export async function searchByVector(
  vector: number[],
  topK = DEFAULT_TOP_K,
  documentId?: string,
): Promise<RetrievedChunk[]> {
  assertTopK(topK);
  if (vector.length !== VECTOR_SIZE) {
    throw new Error(`query vector has ${vector.length} dimensions, expected ${VECTOR_SIZE}`);
  }

  const { points } = await qdrant.query(COLLECTION_NAME, {
    query: vector,
    limit: topK,
    with_payload: true,
    filter: documentId ? { must: [{ key: "documentId", match: { value: documentId } }] } : undefined,
  });

  return points.map((p) => {
    const { text, ...metadata } = p.payload as ChunkPayload;
    return { id: String(p.id), score: p.score, text, metadata };
  });
}

function assertTopK(topK: number) {
  if (!Number.isInteger(topK) || topK < 1) {
    throw new RangeError(`topK must be a positive integer, got ${topK}`);
  }
}
