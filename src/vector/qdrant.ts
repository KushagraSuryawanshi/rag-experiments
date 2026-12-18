import { QdrantClient } from "@qdrant/js-client-rest";
import type { Document } from "@langchain/core/documents";
import { chunkId } from "./chunk-id";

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
      await ensurePayloadIndexes();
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
  await ensurePayloadIndexes();
}

// Makes filtering by documentId fast. Creating an index that already exists
// is a no-op in Qdrant, so this is safe on every startup.
async function ensurePayloadIndexes() {
  await qdrant.createPayloadIndex(COLLECTION_NAME, {
    field_name: "documentId",
    field_schema: "keyword",
    wait: true,
  });
}

export const UPSERT_BATCH_SIZE = Number(
  process.env.QDRANT_UPSERT_BATCH_SIZE ?? 256,
);
assertUpsertBatchSize(UPSERT_BATCH_SIZE); // fail fast at startup on a bad env value

function assertUpsertBatchSize(size: number) {
  if (!Number.isInteger(size) || size < 1) {
    throw new RangeError(
      `upsert batch size must be a positive integer, got ${size}`,
    );
  }
}

// A type alias, not an interface: Qdrant payloads need an index signature.
export type ChunkPayload = {
  documentId: string;
  chunkIndex: number;
  pageNumber: number;
  text: string;
};

// Writes one point per chunk. IDs come from (documentId, chunkIndex), so
// re-indexing a document overwrites its points instead of duplicating them.
// Everything is validated before the first write, so bad input stores nothing.
export async function upsertChunks(
  documentId: string,
  chunks: Document[],
  vectors: number[][],
  batchSize = UPSERT_BATCH_SIZE,
) {
  assertUpsertBatchSize(batchSize);
  if (chunks.length !== vectors.length) {
    throw new Error(
      `${documentId}: ${chunks.length} chunks but ${vectors.length} vectors; refusing to upsert`,
    );
  }

  const points = chunks.map((chunk, index) => {
    const vector = vectors[index];
    if (!vector || vector.length !== VECTOR_SIZE) {
      throw new Error(
        `${documentId}: vector ${index} has ${vector?.length ?? 0} dimensions, expected ${VECTOR_SIZE}`,
      );
    }
    const pageNumber = chunk.metadata?.loc?.pageNumber;
    if (!Number.isInteger(pageNumber)) {
      throw new Error(
        `${documentId}: chunk ${index} has no loc.pageNumber in its metadata`,
      );
    }
    const payload: ChunkPayload = {
      documentId,
      chunkIndex: index,
      pageNumber,
      text: chunk.pageContent,
    };
    return { id: chunkId(documentId, index), vector, payload };
  });

  let batches = 0;
  for (let start = 0; start < points.length; start += batchSize) {
    // wait: true so a finished job means the points are stored and searchable.
    await qdrant.upsert(COLLECTION_NAME, {
      wait: true,
      points: points.slice(start, start + batchSize),
    });
    batches++;
  }

  return { points: points.length, batches };
}
