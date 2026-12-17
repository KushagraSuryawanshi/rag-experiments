import { QdrantClient } from "@qdrant/js-client-rest";

export const COLLECTION_NAME = "rag-evaluation-lab";
export const VECTOR_SIZE = 1536; // text-embedding-3-small output dimensions
export const DISTANCE = "Cosine";

export const qdrant = new QdrantClient({
  url: process.env.QDRANT_URL ?? "http://127.0.0.1:6333",
});

// Creates the collection if missing. Never deletes or recreates: an existing
// collection with a different config is an error to resolve by hand.
export async function ensureCollection() {
  if (!(await qdrant.collectionExists(COLLECTION_NAME)).exists) {
    try {
      await qdrant.createCollection(COLLECTION_NAME, {
        vectors: { size: VECTOR_SIZE, distance: DISTANCE },
      });
      return;
    } catch (err) {
      // Another process may have created it first; otherwise it's a real failure.
      if (!(await qdrant.collectionExists(COLLECTION_NAME)).exists) throw err;
    }
  }

  const { config } = await qdrant.getCollection(COLLECTION_NAME);
  const vectors = config.params.vectors;
  if (
    !vectors ||
    !("size" in vectors) ||
    vectors.size !== VECTOR_SIZE ||
    vectors.distance !== DISTANCE
  ) {
    throw new Error(
      `Collection "${COLLECTION_NAME}" exists with config ${JSON.stringify(vectors)}, ` +
        `expected { size: ${VECTOR_SIZE}, distance: "${DISTANCE}" }. Not modifying it.`,
    );
  }
}
