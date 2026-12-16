import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";

// Shared by the vector and vectorless pipelines.
// Returns one Document per page; metadata keeps `source` and `loc.pageNumber`.
export const loadPdf = (filePath: string) => new PDFLoader(filePath).load();
