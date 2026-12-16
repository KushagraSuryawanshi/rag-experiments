import type { Document } from "@langchain/core/documents";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

// Exported so evaluation runs can record the exact chunking parameters.
export const CHUNK_SIZE = 1000;
export const CHUNK_OVERLAP = 200;

const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: CHUNK_SIZE,
  chunkOverlap: CHUNK_OVERLAP,
});

// Each chunk inherits its page's metadata, plus `loc.lines` inside that page.
export const chunkDocuments = (docs: Document[]) => splitter.splitDocuments(docs);
