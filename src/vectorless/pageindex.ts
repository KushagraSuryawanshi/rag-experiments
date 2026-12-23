import { join } from "node:path";

// Thin adapter over pageindex_read.py: the PageIndex SDK is Python-only, so
// each call runs the CLI and parses its JSON stdout. Reads the local
// .pageindex/ store; no model calls.

const ROOT = join(import.meta.dir, "..", "..");
const SCRIPT = join(import.meta.dir, "pageindex_read.py");
export const PAGEINDEX_PYTHON =
  process.env.PAGEINDEX_PYTHON ??
  join(
    ROOT,
    ".venv",
    process.platform === "win32" ? "Scripts/python.exe" : "bin/python",
  );

export interface TreeNode {
  title: string;
  node_id: string;
  start_index: number; // first page, 1-based
  end_index: number; // last page, inclusive
  summary?: string;
  key_items?: string[];
  nodes?: TreeNode[];
}

export interface PageContent {
  page: number;
  text: string;
}

async function runRead<T>(args: string[]): Promise<T> {
  const proc = Bun.spawn([PAGEINDEX_PYTHON, SCRIPT, ...args], {
    cwd: ROOT,
    stdout: "pipe",
    stderr: "pipe",
  });
  const [stdout, stderr, code] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  if (code !== 0) {
    throw new Error(
      `pageindex_read ${args[0]} failed (exit ${code}): ${stderr.trim() || "no stderr"}`,
    );
  }
  try {
    return JSON.parse(stdout) as T;
  } catch {
    throw new Error(
      `pageindex_read ${args[0]} returned invalid JSON: ${stdout.slice(0, 200)}`,
    );
  }
}

export function getDocumentStructure(documentId: string): Promise<TreeNode[]> {
  return runRead(["tree", documentId]);
}

// pages: "5-7", "3,8" or "12", as the Python SDK accepts.
export function getPageContent(
  documentId: string,
  pages: string,
): Promise<PageContent[]> {
  return runRead(["pages", documentId, pages]);
}
