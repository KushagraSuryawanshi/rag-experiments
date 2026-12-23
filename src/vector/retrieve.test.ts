import { afterEach, beforeEach, describe, expect, mock, spyOn, test } from "bun:test";
import { chunkId } from "./chunk-id";
import { COLLECTION_NAME, VECTOR_SIZE, qdrant } from "./qdrant";

// Stand-in for OpenAI: no API key or network needed.
const queryVector = new Array(VECTOR_SIZE).fill(0.1);
const embedTexts = mock(async (texts: string[]) => ({
  vectors: texts.map(() => queryVector),
  usage: { model: "test", promptTokens: 1, requests: 1 },
}));
mock.module("./embed", () => ({ embedTexts }));
const { DEFAULT_TOP_K, retrieve } = await import("./retrieve");

const payload = (i: number) => ({ documentId: "doc-1", chunkIndex: i, pageNumber: 2, text: `chunk ${i}` });

let query: ReturnType<typeof spyOn<typeof qdrant, "query">>;
beforeEach(() => {
  embedTexts.mockClear();
  query = spyOn(qdrant, "query").mockResolvedValue({
    points: [
      { id: chunkId("doc-1", 4), version: 1, score: 0.91, payload: payload(4) },
      { id: chunkId("doc-1", 0), version: 1, score: 0.72, payload: payload(0) },
    ],
  });
});
afterEach(() => query.mockRestore());

describe("retrieve", () => {
  test("returns chunks with score, text and metadata, best first, plus embedding usage", async () => {
    const { chunks, usage } = await retrieve("what is attention?");
    expect(usage).toEqual({ model: "test", promptTokens: 1, requests: 1 });
    expect(chunks).toEqual([
      {
        id: chunkId("doc-1", 4),
        score: 0.91,
        text: "chunk 4",
        metadata: { documentId: "doc-1", chunkIndex: 4, pageNumber: 2 },
      },
      {
        id: chunkId("doc-1", 0),
        score: 0.72,
        text: "chunk 0",
        metadata: { documentId: "doc-1", chunkIndex: 0, pageNumber: 2 },
      },
    ]);
  });

  test("embeds the query and searches with topK defaulting to 5", async () => {
    await retrieve("what is attention?");
    expect(DEFAULT_TOP_K).toBe(5);
    expect(embedTexts).toHaveBeenCalledTimes(1); // usage comes from the same call
    expect(embedTexts).toHaveBeenCalledWith(["what is attention?"]);
    const [collection, body] = query.mock.calls[0]!;
    expect(collection).toBe(COLLECTION_NAME);
    expect(body).toMatchObject({ query: queryVector, limit: 5, with_payload: true });
    expect(body?.filter).toBeUndefined();
  });

  test("honours a custom topK and documentId filter", async () => {
    await retrieve("q", 3, "doc-7");
    expect(query.mock.calls[0]![1]).toMatchObject({
      limit: 3,
      filter: { must: [{ key: "documentId", match: { value: "doc-7" } }] },
    });
  });

  test("rejects an empty query or bad topK without calling OpenAI or Qdrant", async () => {
    await expect(retrieve("   ")).rejects.toThrow("query must not be empty");
    await expect(retrieve("q", 0)).rejects.toThrow(RangeError);
    await expect(retrieve("q", 2.5)).rejects.toThrow(RangeError);
    expect(embedTexts).not.toHaveBeenCalled();
    expect(query).not.toHaveBeenCalled();
  });
});
