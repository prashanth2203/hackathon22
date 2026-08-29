# Low-Level Design (LLD): Multimodal Knowledge Engine (Gambit)

## 1. Executive Summary & System Objectives

The **Multimodal Knowledge Engine** is an ingestion and hybrid-search engine optimized for low memory footprint, zero PyTorch runtime overhead, and deterministic ingestion quality evaluation.

### Key Objectives & Constraints
- **Resource Footprint**: Operates within strict memory bounds (< 1GB for API container, < 512MB for Qdrant).
- **Streaming Pipeline**: Uses Python generator pipelines (`Generator[KnowledgeUnit, None, None]`) to process large documents without full in-memory buffering.
- **Multimodal Support**: Ingests Markdown, Spreadsheets (CSV/XLSX), HTML, PDF, Images (OCR), and Audio/Video (Whisper transcription + frame OCR).
- **Dual-Index Hybrid Retrieval**: Combines dense vector search (Qdrant with ONNX int8 quantization) and lexical keyword search (SQLite FTS5 BM25) fused via Reciprocal Rank Fusion (RRF).
- **Ingestion Quality Evaluation**: Evaluates parsing fidelity, semantic coherence, context retention, and boundary integrity deterministically without costly LLM calls.

---

## 2. System Architecture & Component Connections

### 2.1 High-Level Ingestion & Retrieval Pipeline

```mermaid
flowchart TD
    subgraph Ingestion_Flow ["Ingestion Pipeline (Streaming)"]
        A[Incoming File Upload] --> B{Format Router}
        B -->|MD/MDX| E1[MarkdownExtractor]
        B -->|CSV/XLSX| E2[SpreadsheetExtractor]
        B -->|HTML/HTM| E3[HTMLExtractor]
        B -->|PDF| E4[PDFExtractor]
        B -->|Images| E5[ImageExtractor]
        B -->|Audio/Video| E6[MediaExtractor]

        E1 --> C1[ASTChunker]
        E2 --> C2[MatrixChunker]
        E3 --> C3[Direct Yield]
        E4 --> C4[LayoutChunker]
        E5 --> C5[Direct Yield]
        E6 --> C6[TemporalChunker]

        C1 & C2 & C3 & C4 & C5 & C6 --> V[Evaluator Engine]
        V --> V1[ParsingEvaluator]
        V --> V2[ChunkingEvaluator]

        V1 & V2 --> KU[Enriched KnowledgeUnits]
        
        KU --> S1[FTS5Store: SQLite BM25 Index]
        KU --> EMB[LeanEmbeddings: fastembed ONNX]
        EMB --> S2[VectorStore: Qdrant Scalar INT8]
    end

    subgraph Query_Flow ["Search & Retrieval Pipeline"]
        Q[Search Query] --> QE[LeanEmbeddings]
        Q --> QS[Query Sanitizer]
        
        QE --> Q_Dense[Dense Vector Search]
        QS --> Q_Sparse[SQLite FTS5 BM25 Search]
        
        Q_Dense --> VS_Res[Qdrant Dense Top-K]
        Q_Sparse --> FTS_Res[FTS5 Sparse Top-K]
        
        VS_Res & FTS_Res --> RRF[HybridStore: Reciprocal Rank Fusion]
        RRF --> Res[Final Ranked Search Results]
    end
```

---

## 3. Data Models & Domain Entities

All core entities are defined using Pydantic models in [`src/models/schema.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/models/schema.py).

### 3.1 Class Diagram

```mermaid
classDiagram
    class KnowledgeUnit {
        +str unit_id
        +str document_id
        +str media_type
        +Content content
        +Context context
        +Structure structure
        +MetadataFilter metadata_filter
        +IngestionEval ingestion_evaluation
    }

    class Content {
        +str text
        +Optional~str~ markdown_summary
    }

    class Context {
        +List~str~ breadcrumbs
        +Optional~str~ parent_id
        +Optional~str~ prev_id
        +Optional~str~ next_id
        +List~str~ child_ids
        +List~str~ related_ids
    }

    class Structure {
        +int depth
        +str element_type
        +Optional~str~ page_or_sheet_name
        +Optional~List~int~~ row_index_range
        +Optional~Dict~str, float~~ temporal_window
        +Optional~List~float~~ bounding_box
    }

    class MetadataFilter {
        +str extraction_method
        +str chunking_strategy
        +bool llm_used
        +Optional~str~ local_model_name
        +float confidence_score
        +Optional~int~ token_count
        +Optional~int~ character_count
        +List~str~ entity_ids
        +List~str~ exact_keywords
        +Optional~float~ numeric_amount
        +Optional~str~ date_iso
    }

    class IngestionEval {
        +float parsing_fidelity
        +float semantic_coherence
        +float context_retention
        +float boundary_integrity
    }

    KnowledgeUnit *-- Content
    KnowledgeUnit *-- Context
    KnowledgeUnit *-- Structure
    KnowledgeUnit *-- MetadataFilter
    KnowledgeUnit *-- IngestionEval
```

### 3.2 Field Specifications

| Component | Field | Type | Description |
|---|---|---|---|
| **KnowledgeUnit** | `unit_id` | `str` | Unique chunk identifier |
| | `document_id` | `str` | Source filename or path |
| | `media_type` | `str` | MIME/format type (`markdown`, `spreadsheet`, `pdf`, `image`, `audio`, `video`) |
| **Content** | `text` | `str` | Extracted textual content |
| | `markdown_summary` | `Optional[str]` | Optional contextual summary / table header metadata |
| **Context** | `breadcrumbs` | `List[str]` | Hierarchical path (e.g. `["doc.pdf", "Page 2"]` or speech timestamps) |
| | `prev_id` / `next_id` | `Optional[str]` | Sequential links between temporal/document chunks |
| **Structure** | `depth` | `int` | AST or layout nesting depth (e.g. H1=1, H2=2) |
| | `element_type` | `str` | `markdown_chunk`, `spreadsheet_batch`, `pdf_page`, `video_ocr`, `transcript_segment` |
| | `temporal_window` | `Optional[Dict]` | Media timestamps: `{"start": float, "end": float}` |
| | `row_index_range` | `Optional[List[int]]`| Spreadsheet row span: `[start_row, end_row]` |
| **MetadataFilter**| `extraction_method` | `str` | Extractor engine name (e.g. `markdown_it_ast`, `pypdf`, `faster_whisper_int8`) |
| | `chunking_strategy` | `str` | Chunker strategy (e.g. `ast_heading_depth`, `matrix_batch`, `temporal_sentence`) |
| **IngestionEval** | `parsing_fidelity` | `float` | OCR/text noise ratio ($0.0 \dots 1.0$) |
| | `semantic_coherence` | `float` | Sentence boundary completeness ($0.0 \dots 1.0$) |
| | `context_retention` | `float` | Breadcrumb/context presence ($0.0 \dots 1.0$) |
| | `boundary_integrity` | `float` | Chunk length suitability ($0.0 \dots 1.0$) |

---

## 4. Ingestion Pipeline Details

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant Server as FastAPI Server
    participant Router as Extractor / Chunker
    participant Evaluator as Evaluation Engine
    participant Embed as LeanEmbeddings (ONNX)
    participant FTS as SQLite FTS5 Store
    participant Qdrant as Qdrant Vector DB

    Client->>Server: POST /api/ingest (multipart file)
    Server->>Server: Save to temp_uploads/
    Server->>Router: Route file to specific Extractor & Chunker
    Router-->>Server: Yields list of KnowledgeUnits (Stream)
    
    loop For each KnowledgeUnit
        Server->>Evaluator: Evaluate parsing_fidelity & chunking_coherence
        Evaluator-->>Server: IngestionEval scores
    end

    Server->>FTS: index_units(chunks)
    FTS-->>Server: OK (BM25 Table updated)

    Server->>Embed: embed_documents(texts)
    Embed-->>Server: Yields dense vector list (384-dim)

    Server->>Server: Generate deterministic UUIDv5 for unit_ids
    Server->>Qdrant: upsert(PointStruct[id, vector, payload])
    Qdrant-->>Server: OK (Quantized INT8 on-disk)

    Server->>Server: Remove temp file
    Server-->>Client: 200 OK {message, chunks_indexed}
```

### 4.1 Extractor Layer Breakdown

```mermaid
classDiagram
    class BaseExtractor {
        <<abstract>>
        +extract(file_path: str, **kwargs) Generator~KnowledgeUnit~*
    }

    class MarkdownExtractor {
        -MarkdownIt md
        +extract(file_path: str) Generator~KnowledgeUnit~
    }

    class HTMLExtractor {
        -List~str~ container_tags
        +extract(file_path: str) Generator~KnowledgeUnit~
    }

    class PDFExtractor {
        +extract(file_path: str) Iterator~KnowledgeUnit~
    }

    class SpreadsheetExtractor {
        +extract(file_path: str) Generator~KnowledgeUnit~
    }

    class ImageExtractor {
        +extract(file_path: str) Iterator~KnowledgeUnit~
    }

    class MediaExtractor {
        +extract(file_path: str) Iterator~KnowledgeUnit~
    }

    BaseExtractor <|-- MarkdownExtractor
    BaseExtractor <|-- HTMLExtractor
    BaseExtractor <|-- PDFExtractor
    BaseExtractor <|-- SpreadsheetExtractor
    BaseExtractor <|-- ImageExtractor
    BaseExtractor <|-- MediaExtractor
```

1. **`MarkdownExtractor`** ([`src/extractors/markdown.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/markdown.py)):
   - Uses `markdown-it-py` with CommonMark AST parser.
   - Streams heading open tags, paragraphs, fences, and code blocks with AST depth.
2. **`HTMLExtractor`** ([`src/extractors/html.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/html.py)):
   - Uses `selectolax.parser.HTMLParser` (C-based Modest engine).
   - Decomposes boilerplate tags (`<script>`, `<style>`, `<nav>`, `<footer>`, `<header>`).
   - Extracts semantic containers (`<article>`, `<section>`, `<main>`, `<div>`, `<p>`).
3. **`PDFExtractor`** ([`src/extractors/pdf.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/pdf.py)):
   - Pure Python `pypdf.PdfReader` to prevent native compilation issues on Windows.
   - Iterates pages streaming page-level text, page numbers, and breadcrumbs.
4. **`SpreadsheetExtractor`** ([`src/extractors/spreadsheet.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/spreadsheet.py)):
   - `openpyxl.load_workbook(read_only=True, data_only=True)`.
   - Iterates rows streaming structured key-value formatted text (`Col: Val | Col2: Val2`).
   - Memory consumption is $< 25$ MB even on large workbooks.
5. **`ImageExtractor`** ([`src/extractors/image.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/image.py)):
   - Pillow (`PIL.Image`) + `pytesseract.image_to_string`.
   - Produces single image OCR KnowledgeUnits with full image context.
6. **`MediaExtractor`** ([`src/extractors/media.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/media.py)):
   - **Video OCR**: OpenCV `cv2.VideoCapture` extracts frames every 5s (`frame_interval = fps * 5`), applies Tesseract OCR for text in slides/diagrams.
   - **Audio Transcript**: `faster_whisper.WhisperModel("tiny", device="cpu", compute_type="int8")` produces segmented speech transcripts with millisecond timestamps and linked `prev_id`/`next_id`.

---

### 4.2 Chunker Layer Breakdown

```mermaid
classDiagram
    class BaseChunker {
        <<abstract>>
        +chunk(stream: Iterable~KnowledgeUnit~) Generator~KnowledgeUnit~*
    }

    class ASTChunker {
        -int max_tokens
        -int max_chars
        +chunk(stream) Generator~KnowledgeUnit~
    }

    class MatrixChunker {
        -int batch_size
        +chunk(stream) Generator~KnowledgeUnit~
    }

    class LayoutChunker {
        -float y_tolerance
        -int max_chunk_chars
        +chunk(stream) Iterator~KnowledgeUnit~
    }

    class TemporalChunker {
        -float max_gap_seconds
        -int max_chunk_chars
        +chunk(stream) Iterator~KnowledgeUnit~
    }

    BaseChunker <|-- ASTChunker
    BaseChunker <|-- MatrixChunker
    BaseChunker <|-- LayoutChunker
    BaseChunker <|-- TemporalChunker
```

| Chunker | Mechanism | Boundary Criteria |
|---|---|---|
| **`ASTChunker`** | Markdown AST Hierarchy | Heading depth change ($depth_{new} < depth_{curr}$) or max token limit (500 tokens / 2000 chars). |
| **`MatrixChunker`** | Batch matrix windowing | 50 rows per batch or sheet transition. Generates markdown summary with row ranges. |
| **`LayoutChunker`** | Spatial grouping | Groups page units, computes estimated token counts and character length. |
| **`TemporalChunker`** | Time-window aggregation | Groups segments within silence boundary gap (`max_gap_seconds=2.0`) and max chars (`1500`). |

---

### 4.3 Deterministic Ingestion Evaluation Layer

Ingestion evaluation runs locally without external LLM latency or cost:

```mermaid
flowchart LR
    Unit[KnowledgeUnit] --> P_Eval[ParsingEvaluator]
    Unit --> C_Eval[ChunkingEvaluator]

    P_Eval --> PF[parsing_fidelity]
    C_Eval --> SC[semantic_coherence]
    C_Eval --> CR[context_retention]
    C_Eval --> BI[boundary_integrity]

    PF & SC & CR & BI --> IE[IngestionEval Object]
```

1. **`ParsingEvaluator`** ([`src/evaluators/parsing.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/evaluators/parsing.py)):
   $$\text{parsing\_fidelity} = \frac{\text{Count of valid alphanumeric and standard punctuation}}{\text{Total non-whitespace characters}}$$
   Detects and penalizes unreadable OCR garbage and binary artifacts.
2. **`ChunkingEvaluator`** ([`src/evaluators/chunking.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/evaluators/chunking.py)):
   - **`semantic_coherence`**: Base $1.0$. Penalizes $-0.15$ if chunk does not end with sentence punctuation (`[.!?:]`), excluding tabular rows.
   - **`context_retention`**: Base $1.0$. Penalizes $-0.30$ if `breadcrumbs` and `parent_id` are absent.
   - **`boundary_integrity`**: Base $1.0$. Penalizes $-0.40$ if character length $< 20$, or $-0.50$ if character length $> 8000$.

---

## 5. Storage, Indexing & Hybrid Retrieval

### 5.1 Storage Architecture

```mermaid
graph LR
    subgraph Storage Engines
        subgraph Qdrant_Store ["Qdrant Vector DB (Port 6333)"]
            Q_Col["Collection: ku_collection"]
            Q_Vec["Dense Vector: 384-dim (Cosine)"]
            Q_Opt["on_disk=True, scalar INT8 (always_ram=False)"]
        end

        subgraph SQLite_Store ["SQLite FTS5 (Disk fts_index.db)"]
            FTS_Table["Virtual Table: knowledge_units"]
            FTS_Cols["(unit_id UNINDEXED, text, markdown_summary, metadata)"]
            FTS_BM25["BM25 Ranking Function"]
        end
    end
```

### 5.2 Reciprocal Rank Fusion (RRF) Retrieval

The retriever executes both indices in parallel and fuses ranking scores via RRF with smoothing constant $k = 60$:

$$RRF\_Score(d) = \sum_{m \in \{\text{Dense}, \text{Sparse}\}} \frac{1}{k + \text{rank}_m(d)}$$

```mermaid
sequenceDiagram
    actor Client
    participant Server as FastAPI (/api/search)
    participant Hybrid as HybridStore
    participant Embed as LeanEmbeddings
    participant Qdrant as VectorStore
    participant FTS as FTS5Store

    Client->>Server: GET /api/search?query=...&limit=10
    Server->>Hybrid: search(query, limit=10)
    
    Hybrid->>Embed: embed_query(query)
    Embed-->>Hybrid: query_vector (384-dim)
    
    par Vector Search
        Hybrid->>Qdrant: search(query_vector, limit=10)
        Qdrant-->>Hybrid: Dense Results (with payload)
    and FTS Keyword Search
        Hybrid->>FTS: search(sanitized_query, limit=10)
        FTS-->>Hybrid: Sparse Results (BM25 rank)
    end

    Hybrid->>Hybrid: Calculate RRF Scores (k=60)
    Hybrid->>Hybrid: Merge Payloads & Sort by hybrid_score DESC
    Hybrid-->>Server: Top-K Fused Results
    Server-->>Client: 200 OK {results: [...]}
```

---

## 6. Component Interactions & File Map

```mermaid
graph TD
    API["src/api/server.py"] --> EXT["src/extractors/*"]
    API --> CHK["src/chunkers/*"]
    API --> EVAL["src/evaluators/*"]
    API --> STO["src/storage/*"]
    API --> MOD["src/models/*"]
    API --> UI["src/ui/* (Static Mount)"]

    EXT --> MOD_SCHEMA["src/models/schema.py"]
    CHK --> MOD_SCHEMA
    EVAL --> MOD_SCHEMA
    STO --> MOD_SCHEMA
    STO --> MOD_EMB["src/models/embeddings.py"]
```

### File Map

| Path | Purpose |
|---|---|
| [`src/api/server.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/api/server.py) | FastAPI service entrypoint, multipart `/api/ingest`, `/api/search`, `/ui` static mount. |
| [`src/models/schema.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/models/schema.py) | Core Pydantic domain models (`KnowledgeUnit`, `Content`, `Structure`, `Context`, `MetadataFilter`, `IngestionEval`). |
| [`src/models/embeddings.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/models/embeddings.py) | `LeanEmbeddings` wrapper around `fastembed` (`BAAI/bge-small-en-v1.5`, ONNX). |
| [`src/models/vlm_client.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/models/vlm_client.py) | `LocalVLMClient` fallback to Ollama (`qwen2-vl-2b`) for complex diagrams. |
| [`src/extractors/base.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/base.py) | Abstract base extractor interface. |
| [`src/extractors/markdown.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/markdown.py) | Markdown AST parser using `markdown-it-py`. |
| [`src/extractors/html.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/html.py) | Fast DOM container parser using `selectolax`. |
| [`src/extractors/pdf.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/pdf.py) | Pure-Python PDF text stream using `pypdf`. |
| [`src/extractors/spreadsheet.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/spreadsheet.py) | Streaming row reader using `openpyxl` (`read_only=True`). |
| [`src/extractors/image.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/image.py) | OCR extractor using `pytesseract` and Pillow. |
| [`src/extractors/media.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/extractors/media.py) | Audio/video transcriber (`faster-whisper` int8) & video frame OCR (`cv2` + `pytesseract`). |
| [`src/chunkers/base.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/chunkers/base.py) | Abstract base chunker interface. |
| [`src/chunkers/ast_chunker.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/chunkers/ast_chunker.py) | Heading depth and token limit chunker for markdown. |
| [`src/chunkers/matrix_chunker.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/chunkers/matrix_chunker.py) | 50-row batching chunker for spreadsheets. |
| [`src/chunkers/layout_chunker.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/chunkers/layout_chunker.py) | Spatial layout chunker for PDF/documents. |
| [`src/chunkers/temporal_chunker.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/chunkers/temporal_chunker.py) | Time-window and silence chunker for media transcripts. |
| [`src/evaluators/base.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/evaluators/base.py) | Abstract base evaluator interface. |
| [`src/evaluators/parsing.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/evaluators/parsing.py) | Deterministic parsing fidelity evaluator. |
| [`src/evaluators/chunking.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/evaluators/chunking.py) | Deterministic semantic coherence, context retention, and boundary integrity evaluator. |
| [`src/storage/vector_store.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/storage/vector_store.py) | Qdrant client manager with disk persistence & int8 quantization. |
| [`src/storage/fts_store.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/storage/fts_store.py) | SQLite FTS5 full-text keyword index manager with BM25 ranking. |
| [`src/storage/hybrid_store.py`](file:///c:/Users/Munna/Desktop/gambit-v2/src/storage/hybrid_store.py) | Unified hybrid search engine implementing Reciprocal Rank Fusion (RRF). |
| [`src/ui/`](file:///c:/Users/Munna/Desktop/gambit-v2/src/ui) | Web console frontend (`index.html`, `style.css`, `app.js`). |

---

## 7. Deployment & Container Topology

```mermaid
graph TD
    subgraph Host_Machine ["Host Environment"]
        subgraph Docker_Compose ["Docker Compose Network (gambit-v2_default)"]
            API_C["knowledge_engine_api<br/>(Port 8000:8000, Memory Limit: 1G)"]
            QDRANT_C["knowledge_engine_qdrant<br/>(Port 6333:6333, Memory Limit: 512M)"]
            
            API_C -->|HTTP / gRPC| QDRANT_C
            API_C --> FTS_VOL[("fts_data Volume<br/>/app/data")]
            QDRANT_C --> QDRANT_VOL[("qdrant_data Volume<br/>/qdrant/storage")]
        end
    end
```
