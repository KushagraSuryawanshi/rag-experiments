// Joins a run file (eval/run.ts) with its scores file (eval/judge.ts) on
// runId + questionId + mode and prints Markdown tables per retrieval mode.
// Reads files only: no API calls, nothing is rerun.
// Usage: bun eval/summarize.ts <run.jsonl> [scores.jsonl]  (default: <run>.scores.jsonl)

interface Usage {
  totalTokens: number;
}
export interface RunLine {
  runId: string;
  questionId: string;
  category: string;
  mode: string;
  answerable: boolean;
  error: string | null;
  pageMatch: { hit: boolean } | null;
  usage: {
    generation: Usage;
    retrieval: [string, Usage][];
    embedding: { promptTokens: number }[];
  } | null;
  latencyMs: { retrieval?: number; generation?: number; total: number };
}
export interface ScoreLine {
  runId: string;
  questionId: string;
  mode: string;
  scores: {
    abstained: boolean;
    correctness: number;
    faithfulness: number;
  } | null;
  error: string | null;
}

const key = (r: { runId: string; questionId: string; mode: string }) =>
  `${r.runId}|${r.questionId}|${r.mode}`;
const avg = (xs: number[]) =>
  xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN;
const num = (x: number, digits = 2) =>
  Number.isNaN(x) ? "–" : x.toFixed(digits);
const rate = (hits: number, n: number) =>
  n ? `${hits}/${n} (${Math.round((100 * hits) / n)}%)` : "–";
const table = (head: string[], rows: string[][]) =>
  [head, head.map(() => "---"), ...rows]
    .map((cells) => `| ${cells.join(" | ")} |`)
    .join("\n");

export function summarize(runs: RunLine[], scores: ScoreLine[]): string {
  const scoreByKey = new Map<string, ScoreLine>();
  const issues: string[] = [];
  for (const s of scores) {
    if (scoreByKey.has(key(s)))
      issues.push(`duplicate score for ${s.questionId} / ${s.mode}`);
    scoreByKey.set(key(s), s);
  }
  const runKeys = new Set(runs.map(key));
  for (const s of scores)
    if (!runKeys.has(key(s)))
      issues.push(`score without a run record: ${s.questionId} / ${s.mode}`);

  // Join; keep each run with its score (if any).
  const joined = runs.map((run) => ({ run, score: scoreByKey.get(key(run)) }));

  for (const { run, score } of joined) {
    const id = `${run.questionId} / ${run.mode}`;
    if (run.error) issues.push(`failed run: ${id}: ${run.error}`);
    else if (!score) issues.push(`not judged: ${id}`);
    else if (score.error || !score.scores)
      issues.push(`judge error: ${id}: ${score.error}`);
  }

  const modes = [...new Set(runs.map((r) => r.mode))];
  const categories = [...new Set(runs.map((r) => r.category))];
  
  const ok = (mode: string) =>
    joined.filter(({ run }) => run.mode === mode && !run.error);
  const judged = (mode: string) =>
    ok(mode).flatMap(({ run, score }) =>
      score?.scores ? [{ run, s: score.scores }] : [],
    );

  const quality = modes.map((mode) => {
    const j = judged(mode);
    const pages = ok(mode).filter(({ run }) => run.pageMatch);
    const answerable = j.filter(({ run }) => run.answerable);
    const unanswerable = j.filter(({ run }) => !run.answerable);
    return [
      mode,
      `${ok(mode).length}/${joined.filter(({ run }) => run.mode === mode).length}`,
      rate(pages.filter(({ run }) => run.pageMatch!.hit).length, pages.length),
      num(avg(j.map(({ s }) => s.correctness))),
      num(avg(j.map(({ s }) => s.faithfulness))),
      rate(
        unanswerable.filter(({ s }) => s.abstained).length,
        unanswerable.length,
      ),
      rate(answerable.filter(({ s }) => s.abstained).length, answerable.length),
    ];
  });

  const cost = modes.map((mode) => {
    const rs = ok(mode).map(({ run }) => run);
    const withUsage = rs.filter((r) => r.usage);
    const sum = (xs: Usage[]) => xs.reduce((n, u) => n + u.totalTokens, 0);
    return [
      mode,
      num(avg(rs.map((r) => r.latencyMs.retrieval ?? NaN)), 0),
      num(avg(rs.map((r) => r.latencyMs.generation ?? NaN)), 0),
      num(avg(rs.map((r) => r.latencyMs.total)), 0),
      num(
        avg(withUsage.map((r) => sum(r.usage!.retrieval.map(([, u]) => u)))),
        0,
      ),
      num(avg(withUsage.map((r) => r.usage!.generation.totalTokens)), 0),
      num(
        avg(
          withUsage.map((r) =>
            sum([r.usage!.generation, ...r.usage!.retrieval.map(([, u]) => u)]),
          ),
        ),
        0,
      ),
      num(
        avg(
          withUsage.map((r) =>
            r.usage!.embedding.reduce((n, e) => n + e.promptTokens, 0),
          ),
        ),
        0,
      ),
    ];
  });

  const byCategory = categories.map((category) => [
    category,
    ...modes.map((mode) => {
      const xs = judged(mode)
        .filter(({ run }) => run.category === category)
        .map(({ s }) => s.correctness);
      return xs.length ? `${num(avg(xs))} (n=${xs.length})` : "–";
    }),
  ]);

  return [
    `# Benchmark summary`,
    ``,
    `Runs: ${runs.length} records, ${scores.length} scores, run ID(s): ${[...new Set(runs.map((r) => r.runId))].join(", ")}`,
    ``,
    `## Quality`,
    ``,
    table(
      [
        "Mode",
        "Succeeded",
        "Page match",
        "Correctness (0–2)",
        "Faithfulness (0–2)",
        "Correct abstentions",
        "False abstentions",
      ],
      quality,
    ),
    ``,
    `Page match counts answerable questions only. Correct abstentions: abstained on unanswerable questions. False abstentions: abstained on answerable ones.`,
    ``,
    `## Latency and tokens (averages per question)`,
    ``,
    table(
      [
        "Mode",
        "Retrieval ms",
        "Generation ms",
        "Total ms",
        "Retrieval LLM tokens",
        "Generation tokens",
        "All LLM tokens",
        "Embedding tokens",
      ],
      cost,
    ),
    ``,
    `## Correctness by category`,
    ``,
    table(["Category", ...modes], byCategory),
    ``,
    `## Missing or failed records`,
    ``,
    issues.length ? issues.map((i) => `- ${i}`).join("\n") : "None.",
    ``,
  ].join("\n");
}

async function readJsonl<T>(path: string): Promise<T[]> {
  const file = Bun.file(path);
  if (!(await file.exists())) throw new Error(`no such file: ${path}`);
  return (await file.text())
    .split("\n")
    .filter((l) => l.trim())
    .map((l, i) => {
      try {
        return JSON.parse(l) as T;
      } catch {
        throw new Error(`${path}:${i + 1} is not valid JSON`);
      }
    });
}

if (import.meta.main) {
  const [runPath, scoresArg] = process.argv.slice(2);
  if (!runPath?.endsWith(".jsonl") || runPath.endsWith(".scores.jsonl")) {
    console.error("usage: bun eval/summarize.ts <run.jsonl> [scores.jsonl]");
    process.exit(1);
  }
  try {
    const scoresPath =
      scoresArg ?? runPath.replace(/\.jsonl$/, ".scores.jsonl");
    console.log(
      summarize(
        await readJsonl<RunLine>(runPath),
        await readJsonl<ScoreLine>(scoresPath),
      ),
    );
  } catch (e) {
    console.error(e instanceof Error ? e.message : String(e));
    process.exit(1);
  }
}
