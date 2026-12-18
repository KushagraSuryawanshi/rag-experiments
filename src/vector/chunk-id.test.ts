import { describe, expect, test } from "bun:test";
import { validate, version } from "uuid";
import { chunkId } from "./chunk-id";

describe("chunkId", () => {
  test("returns a valid UUID v5", () => {
    const id = chunkId("doc-1", 0);
    expect(validate(id)).toBe(true);
    expect(version(id)).toBe(5);
  });

  test("identical inputs give identical IDs", () => {
    expect(chunkId("doc-1", 3)).toBe(chunkId("doc-1", 3));
  });

  test("is stable across releases (namespace must not change)", () => {
    expect(chunkId("doc-1", 0)).toBe("a05a859d-2560-53e6-9617-798e89364d60");
  });

  test("different chunkIndex gives different IDs", () => {
    expect(chunkId("doc-1", 0)).not.toBe(chunkId("doc-1", 1));
  });

  test("different documentId gives different IDs", () => {
    expect(chunkId("doc-1", 0)).not.toBe(chunkId("doc-2", 0));
  });

  test("no collisions across many documents and chunks", () => {
    const ids = new Set<string>();
    for (let d = 0; d < 50; d++) for (let c = 0; c < 50; c++) ids.add(chunkId(`doc-${d}`, c));
    expect(ids.size).toBe(2500);
  });

  test("documentId and chunkIndex can't be shifted into each other", () => {
    expect(chunkId("doc-1", 23)).not.toBe(chunkId("doc-12", 3));
    expect(chunkId("a:1", 2)).not.toBe(chunkId("a", 12));
  });

  test("rejects invalid input", () => {
    expect(() => chunkId("", 0)).toThrow();
    expect(() => chunkId("doc-1", -1)).toThrow();
    expect(() => chunkId("doc-1", 1.5)).toThrow();
    expect(() => chunkId("doc-1", NaN)).toThrow();
  });
});
