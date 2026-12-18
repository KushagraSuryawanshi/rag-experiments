import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import { Document } from "@langchain/core/documents";
import { chunkId } from "./chunk-id";
import { COLLECTION_NAME, VECTOR_SIZE, qdrant, upsertChunks } from "./qdrant";

const makeChunks = (n: number) =>
  Array.from(
    { length: n },
    (_, i) =>
      new Document<Record<string, any>>({
        pageContent: `chunk ${i}`,
        metadata: {
          source: "x.pdf",
          loc: { pageNumber: Math.floor(i / 2) + 1, lines: { from: 1, to: 2 } },
        },
      }),
  );
const makeVectors = (n: number) =>
  Array.from({ length: n }, (_, i) => new Array(VECTOR_SIZE).fill(i));

let upsert: ReturnType<typeof spyOn<typeof qdrant, "upsert">>;
beforeEach(() => {
  upsert = spyOn(qdrant, "upsert").mockResolvedValue({
    operation_id: 0,
    status: "completed",
  });
});
afterEach(() => upsert.mockRestore());

const sentPoints = () =>
  upsert.mock.calls.flatMap(([, body]) => (body as { points: any[] }).points);

describe("upsertChunks", () => {
  test("builds points with deterministic IDs and the expected payload", async () => {
    const chunks = makeChunks(3);
    const vectors = makeVectors(3);
    await upsertChunks("doc-1", chunks, vectors);

    expect(upsert).toHaveBeenCalledTimes(1);
    const [collection, body] = upsert.mock.calls[0]!;
    expect(collection).toBe(COLLECTION_NAME);
    expect(body).toMatchObject({ wait: true });
    expect(sentPoints()[2]).toEqual({
      id: chunkId("doc-1", 2),
      vector: vectors[2],
      payload: {
        documentId: "doc-1",
        chunkIndex: 2,
        pageNumber: 2,
        text: "chunk 2",
      },
    });
  });

  test("splits points into batches, in order", async () => {
    const result = await upsertChunks(
      "doc-1",
      makeChunks(5),
      makeVectors(5),
      2,
    );

    expect(result).toEqual({ points: 5, batches: 3 });
    expect(
      upsert.mock.calls.map(
        ([, body]) => (body as { points: any[] }).points.length,
      ),
    ).toEqual([2, 2, 1]);
    expect(sentPoints().map((p) => p.payload.chunkIndex)).toEqual([
      0, 1, 2, 3, 4,
    ]);
  });

  test("re-running gives the same IDs, so points are overwritten not duplicated", async () => {
    await upsertChunks("doc-1", makeChunks(3), makeVectors(3));
    await upsertChunks("doc-1", makeChunks(3), makeVectors(3));
    const ids = sentPoints().map((p) => p.id);
    expect(ids.slice(0, 3)).toEqual(ids.slice(3));
  });

  test("empty input makes no requests", async () => {
    expect(await upsertChunks("doc-1", [], [])).toEqual({
      points: 0,
      batches: 0,
    });
    expect(upsert).not.toHaveBeenCalled();
  });

  test("rejects mismatched counts before writing anything", async () => {
    await expect(
      upsertChunks("doc-1", makeChunks(3), makeVectors(2)),
    ).rejects.toThrow("3 chunks but 2 vectors");
    expect(upsert).not.toHaveBeenCalled();
  });

  test("rejects a vector of the wrong size before writing anything", async () => {
    const vectors = makeVectors(3);
    vectors[2] = [1, 2, 3];
    await expect(
      upsertChunks("doc-1", makeChunks(3), vectors, 1),
    ).rejects.toThrow("vector 2 has 3 dimensions");
    expect(upsert).not.toHaveBeenCalled();
  });

  test("rejects a chunk without a page number before writing anything", async () => {
    const chunks = makeChunks(2);
    chunks[1]!.metadata = { source: "x.pdf" };
    await expect(upsertChunks("doc-1", chunks, makeVectors(2))).rejects.toThrow(
      "chunk 1 has no loc.pageNumber",
    );
    expect(upsert).not.toHaveBeenCalled();
  });

  test("rejects an invalid batch size", async () => {
    await expect(
      upsertChunks("doc-1", makeChunks(1), makeVectors(1), 0),
    ).rejects.toThrow(RangeError);
  });
});
