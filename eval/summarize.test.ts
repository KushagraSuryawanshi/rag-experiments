import { describe, expect, test } from "bun:test";

import { summarize, type RunLine, type ScoreLine } from "./summarize";

const u = (totalTokens: number) => ({ totalTokens });
function run(questionId: string, mode: string, over: Partial<RunLine> = {}): RunLine {
  return {
    runId: "r1", questionId, mode, category: questionId.split("-")[0]!, answerable: !questionId.startsWith("unans"),
    error: null, pageMatch: questionId.startsWith("unans") ? null : { hit: true },
    usage: { generation: u(100), retrieval: [["x", u(50)]], embedding: [{ promptTokens: 10 }] },
    latencyMs: { retrieval: 100, generation: 200, total: 300 },
    ...over,
  };
}
const score = (questionId: string, mode: string, correctness: number, faithfulness: number, abstained = false): ScoreLine => ({
  runId: "r1", questionId, mode, scores: { abstained, correctness, faithfulness }, error: null,
});
const row = (md: string, first: string) => md.split("\n").find((l) => l.startsWith(`| ${first} |`))!;

describe("summarize", () => {
  const runs = [
    run("direct-1", "baseline"),
    run("direct-2", "baseline", { pageMatch: { hit: false }, latencyMs: { retrieval: 300, generation: 400, total: 700 } }),
    run("unans-1", "baseline"),
    run("direct-1", "vectorless", { usage: { generation: u(300), retrieval: [["sel", u(200)]], embedding: [] } }),
    run("direct-2", "vectorless", { error: "boom", usage: null, latencyMs: { total: 5 } }),
    run("unans-1", "vectorless"),
  ];
  const scores = [
    score("direct-1", "baseline", 2, 2),
    score("direct-2", "baseline", 0, 2, true), // false abstention
    score("unans-1", "baseline", 2, 2, true), // correct abstention
    score("direct-1", "vectorless", 1, 1),
    // unans-1 / vectorless not judged
    score("ghost-1", "baseline", 2, 2),
  ];
  const md = summarize(runs, scores);

  test("quality per mode: page match, averages, abstentions", () => {
    expect(row(md, "baseline")).toBe("| baseline | 3/3 | 1/2 (50%) | 1.33 | 2.00 | 1/1 (100%) | 1/2 (50%) |");
    // failed run excluded everywhere; unjudged run still counts for page match/latency
    expect(row(md, "vectorless")).toBe("| vectorless | 2/3 | 1/1 (100%) | 1.00 | 1.00 | – | 0/1 (0%) |");
  });

  test("latency and LLM vs embedding tokens are averaged separately", () => {
    const lines = md.split("\n").filter((l) => l.startsWith("| baseline |"));
    expect(lines[1]).toBe("| baseline | 167 | 267 | 433 | 50 | 100 | 150 | 10 |");
  });

  test("correctness by category", () => {
    expect(row(md, "direct")).toBe("| direct | 1.00 (n=2) | 1.00 (n=1) |");
    expect(row(md, "unans")).toBe("| unans | 2.00 (n=1) | – |");
  });

  test("reports failed, unjudged and orphan records", () => {
    expect(md).toContain("- failed run: direct-2 / vectorless: boom");
    expect(md).toContain("- not judged: unans-1 / vectorless");
    expect(md).toContain("- score without a run record: ghost-1 / baseline");
  });

  test("joins on runId too: a score from another run does not match", () => {
    const other = summarize([run("direct-1", "baseline")], [{ ...score("direct-1", "baseline", 2, 2), runId: "r2" }]);
    expect(other).toContain("- not judged: direct-1 / baseline");
  });
});
