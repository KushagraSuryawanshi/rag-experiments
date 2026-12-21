import { describe, expect, test } from "bun:test";
import { RRF_K, reciprocalRankFusion } from "./rrf";

const item = (id: string, score = 0) => ({ id, score });

describe("reciprocalRankFusion", () => {
  test("scores each item as the sum of 1 / (k + rank) across lists", () => {
    const fused = reciprocalRankFusion([[item("a"), item("b")], [item("b"), item("c")]]);
    expect(fused.map((f) => f.item.id)).toEqual(["b", "a", "c"]);
    expect(fused[0]!.rrfScore).toBeCloseTo(1 / (RRF_K + 2) + 1 / (RRF_K + 1));
    expect(fused[1]!.rrfScore).toBeCloseTo(1 / (RRF_K + 1));
    expect(fused[2]!.rrfScore).toBeCloseTo(1 / (RRF_K + 2));
  });

  test("returns each id once, keeping the copy from its best-ranked list", () => {
    const fused = reciprocalRankFusion([[item("x"), item("a", 0.4)], [item("a", 0.9)]]);
    expect(fused.filter((f) => f.item.id === "a")).toHaveLength(1);
    expect(fused.find((f) => f.item.id === "a")!.item.score).toBe(0.9);
  });

  test("an item found by many searches beats one ranked first once", () => {
    const fused = reciprocalRankFusion([
      [item("solo"), item("common")],
      [item("x"), item("common")],
      [item("y"), item("common")],
    ]);
    expect(fused[0]!.item.id).toBe("common");
  });

  test("respects a custom k and handles empty input", () => {
    expect(reciprocalRankFusion([[item("a")]], 0)[0]!.rrfScore).toBe(1);
    expect(reciprocalRankFusion([])).toEqual([]);
    expect(reciprocalRankFusion([[], []])).toEqual([]);
  });
});
