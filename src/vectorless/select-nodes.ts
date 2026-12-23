import {
  GENERATION_MODEL,
  assertCompleted,
  emptyUsage,
  openai,
  toUsage,
  type GenerationUsage,
} from "../generation/generate-answer";
import type { TreeNode } from "./pageindex";

// Vectorless retrieval step 1: the model reads the document tree (titles,
// page ranges, summaries) and picks the nodes likely to hold the answer.
// Page content is fetched later, by the caller.

export const NODE_SELECTION_MODEL =
  process.env.NODE_SELECTION_MODEL ?? GENERATION_MODEL;

export interface NodeSelection {
  nodes: TreeNode[]; // selected nodes, in the model's order
  reason: string;
  invalidIds: string[]; // IDs the model returned that are not in the tree
  usage: GenerationUsage;
}

export const INSTRUCTIONS = `You select sections of a document that are likely to contain the answer to a question.
You get the document's table of contents: one line per node with its node ID, title, page range and summary; indentation shows nesting.
Return:
- reason: one sentence on why these nodes were chosen.
- nodeIds: the IDs of the relevant nodes, most relevant first. Prefer the most specific nodes that cover the answer over their parents. Return an empty list if no node is relevant.
Use only node IDs that appear in the table of contents.`;

const SCHEMA = {
  type: "object",
  properties: {
    reason: { type: "string" },
    nodeIds: { type: "array", items: { type: "string" } },
  },
  required: ["reason", "nodeIds"],
  additionalProperties: false,
} as const;

// Depth-first, so each node maps to its line in the prompt.
function flatten(
  nodes: TreeNode[],
  depth = 0,
): { node: TreeNode; depth: number }[] {
  return nodes.flatMap((node) => [
    { node, depth },
    ...flatten(node.nodes ?? [], depth + 1),
  ]);
}

export function buildTableOfContents(tree: TreeNode[]): string {
  return flatten(tree)
    .map(({ node, depth }) => {
      const summary = node.summary?.trim() ? ` | ${node.summary.trim()}` : "";
      return `${"  ".repeat(depth)}[${node.node_id}] ${node.title} (pages ${node.start_index}-${node.end_index})${summary}`;
    })
    .join("\n");
}

export async function selectNodes(
  question: string,
  tree: TreeNode[],
  model = NODE_SELECTION_MODEL,
): Promise<NodeSelection> {
  const q = question.trim();
  if (!q) throw new Error("query must not be empty");
  if (tree.length === 0) {
    return {
      nodes: [],
      reason: "The document tree is empty.",
      invalidIds: [],
      usage: emptyUsage(model),
    };
  }

  const response = await openai().responses.create({
    model,
    instructions: INSTRUCTIONS,
    input: `Table of contents:\n\n${buildTableOfContents(tree)}\n\nQuestion: ${q}`,
    text: {
      format: {
        type: "json_schema",
        name: "node_selection",
        schema: SCHEMA,
        strict: true,
      },
    },
    store: false,
  });
  assertCompleted(response, "node selection");

  let parsed: { reason: string; nodeIds: string[] };
  try {
    parsed = JSON.parse(response.output_text);
  } catch {
    // e.g. the model refused, so there is no JSON to read.
    throw new Error(
      `node selection returned no valid JSON: ${response.output_text.slice(0, 200)}`,
    );
  }

  // Validate against the tree: keep known IDs once, report the rest.
  const byId = new Map(flatten(tree).map(({ node }) => [node.node_id, node]));
  const ids = [...new Set(parsed.nodeIds.map((id) => id.trim()))];
  return {
    nodes: ids.filter((id) => byId.has(id)).map((id) => byId.get(id)!),
    reason: parsed.reason.trim(),
    invalidIds: ids.filter((id) => !byId.has(id)),
    usage: toUsage(response),
  };
}
