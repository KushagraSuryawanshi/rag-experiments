import { v5 as uuidv5 } from "uuid";

// Fixed namespace for this project's chunk IDs. Never change it: every stored
// chunk ID is derived from it, so a new value would orphan existing points.
export const CHUNK_ID_NAMESPACE = "2566cb42-29cf-477a-a5ca-1ddd866ba7ad";

// Deterministic Qdrant point ID for a chunk: re-indexing the same document
// overwrites its points instead of duplicating them.
export function chunkId(documentId: string, chunkIndex: number): string {
  if (!documentId) throw new Error("documentId must be a non-empty string");
  if (!Number.isInteger(chunkIndex) || chunkIndex < 0) {
    throw new Error(`chunkIndex must be a non-negative integer, got ${chunkIndex}`);
  }
  // The index is last and contains no ":", so the name is unambiguous even
  // when documentId itself contains ":".
  return uuidv5(`${documentId}:${chunkIndex}`, CHUNK_ID_NAMESPACE);
}
