import type { ContextChunk } from "../generation/generate-answer";
import {
  getDocumentStructure,
  getPageContent,
  type TreeNode,
} from "./pageindex";
import { selectNodes } from "./select-nodes";

// tree -> LLM node selection -> page ranges -> unique pages -> page text.
// Each page becomes one ContextChunk, so the result feeds generateAnswer()
// exactly like vector chunks do.

// Unique pages covered by the nodes, in document order.
export function expandPages(nodes: TreeNode[]): number[] {
  const pages = new Set<number>();
  for (const { start_index, end_index } of nodes) {
    for (let p = start_index; p <= end_index; p++) pages.add(p);
  }
  return [...pages].sort((a, b) => a - b);
}

export async function vectorlessRetrieve(question: string, documentId: string) {
  const t0 = performance.now();
  const tree = await getDocumentStructure(documentId);
  const t1 = performance.now();
  const selection = await selectNodes(question, tree);
  const t2 = performance.now();

  const pages = expandPages(selection.nodes);
  const content = pages.length
    ? await getPageContent(documentId, pages.join(","))
    : [];
  const t3 = performance.now();

  const chunks: ContextChunk[] = content.map(({ page, text }) => ({
    text,
    metadata: { documentId, pageNumber: page },
  }));

  return {
    chunks,
    pages,
    selection: {
      nodes: selection.nodes,
      reason: selection.reason,
      invalidIds: selection.invalidIds,
    },
    usage: { selection: selection.usage },
    latencyMs: {
      tree: t1 - t0,
      selection: t2 - t1,
      pages: t3 - t2,
      total: t3 - t0,
    },
  };
}
