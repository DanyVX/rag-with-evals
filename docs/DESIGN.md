# Design

The unit of measurement is a question with a declared evidence set. Source files, normalized pages, chunks, retrieval candidates, packed evidence and model answers have separate identities. A result must make those choices inspectable.

## Decision log

### 2026-12-13 · Reproducible inputs and offline tests

- Chose the versioned Python 3.11.17 HTML release over a rolling archive. The rolling download returned a different digest from the one in the historical run. Verify the compressed inputs and the extracted HTML inventory. Ignore Sphinx's duplicate text sources and indexes.
- Chose MIT-licensed pdfminer.six over PyMuPDF to avoid adding an AGPL dependency. Use page coordinates to remove repeating margins, preserve page numbers and flag likely columns. A script heuristic flags mixed or non-Latin content. Latin script alone cannot identify English.
- Preserve every parsed page for incremental ingestion. Use SimHash bands to select candidates and Jaccard similarity over word shingles to confirm near matches. The approximation can miss duplicates. Keeping the original pages lets another copy take over when the first file disappears.
- Pin CPU model files by repository revision and SHA-256. Download them only through an explicit command. Keep the optional sentence-transformers adapter for users with their own checkpoints. Whitespace tokenization supports the offline lexical baseline. Neural runs require the matching tokenizer and reserve space for special tokens.
- Split using tokenizer offsets into the original string. Wordpiece decoding changes spelling, punctuation and code. Respect section and block boundaries where possible. Blocks longer than the budget are split explicitly.
- Implement BM25 postings with positive log1p IDF so common terms have defined scores even on a tiny corpus. Keep compound identifiers and index their components. Normalize case, common unit spacing and accents on both sides. Skip zero-overlap candidates. This trades precision on ambiguous terms for recall.
- Use SQLite as the durable source of truth for vectors, metadata and the version digest. Rebuild FAISS FlatIP in memory on open. This increases startup work but avoids inconsistent files after a crash. Readers retain one immutable snapshot. A writer checks the previous version within its transaction. Cache document vectors by model revision, preprocessing version and content with bounded FIFO retention.
- Run the base suite on CPU without network calls. Replay fixture answers to test wiring. Keep network-dependent dependency auditing separate from behavioral checks. A passing replay measures integration only.
