import { describe, expect, test } from "bun:test";

import { matchPages, type Question } from "./run";

describe("matchPages", () => {
  test("any: one relevant page is a hit", () => {
    expect(matchPages({ relevantPages: [1, 8], pageMatch: "any" }, [3, 8])).toEqual({ rule: "any", matchedPages: [8], hit: true });
    expect(matchPages({ relevantPages: [1, 8], pageMatch: "any" }, [3, 4])).toEqual({ rule: "any", matchedPages: [], hit: false });
  });

  test("all: every relevant page is needed", () => {
    expect(matchPages({ relevantPages: [7, 8, 9], pageMatch: "all" }, [7, 9])!.hit).toBe(false);
    expect(matchPages({ relevantPages: [7, 8, 9], pageMatch: "all" }, [6, 7, 8, 9])).toEqual({ rule: "all", matchedPages: [7, 8, 9], hit: true });
  });

  test("unanswerable: no match computed", () => {
    expect(matchPages({ relevantPages: [], pageMatch: null }, [1, 2])).toBeNull();
  });

  test("every dataset question has a valid page rule", async () => {
    const { questions } = (await Bun.file(`${import.meta.dir}/dataset.json`).json()) as { questions: Question[] };
    for (const q of questions) {
      expect(q.answerable ? ["any", "all"] : [null]).toContain(q.pageMatch);
      expect(q.relevantPages.length > 0).toBe(q.answerable);
    }
  });
});
