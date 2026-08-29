# High-Level Design (HLD): Multimodal Knowledge Engine

This document provides a comprehensive overview of the data flow, modular architecture, and performance characteristics (memory footprint, latency) of the Enterprise Multimodal Knowledge Engine.

---

## 1. System Architecture & Data Flow

The system is built on a **Deterministic-First** architecture. Instead of passing entire raw documents to heavy LLMs (which is slow, memory-intensive, and prone to hallucination), the system routes files to highly specialized, format-specific extraction engines.

### Data Flow Diagram

```mermaid
graph TD
    %% User Input
    User((User Upload)) --> API[FastAPI Server]
    
    %% Routing
    API -- ".md, .html" --> Router_Text[Text / Web Extractors]
    API -- ".pdf" --> Router_Doc[Document Extractors]
    API -- ".xlsx, .csv" --> Router_Data[Matrix Extractors]
    API -- ".mp4, .wav, .jpg" --> Router_Media[Media / Visual Extractors]
    
    %% Extraction & Chunking Phase
    subgraph Extraction Layer
        Router_Text --> CH1[AST / DOM Chunking]
        Router_Doc --> CH2[Semantic Layout Chunking]
        Router_Data --> CH3[Row-by-Row Chunking]
        Router_Media -->|faster-whisper| CH4[Temporal Audio Chunking]
        Router_Media -->|pytesseract| CH5[Temporal Visual OCR Chunking]
    end
    
    %% Evaluation Phase (Module 3)
    subgraph Evaluation Layer
        CH1 & CH2 & CH3 & CH4 & CH5 --> Eval[Evaluation Engine]
        Eval -->|ParsingFidelity| Score1
        Eval -->|SemanticCoherence| Score2
    end
    
    %% Embedding & Storage Phase
    subgraph Persistence Layer
        Eval --> Embed[FastEmbed Model]
        Embed -->|Dense Vectors| Qdrant[(Qdrant Vector DB)]
        Eval -->|Raw Text| FTS[(SQLite FTS5 DB)]
    end
    
    %% Search Phase
    Search((User Query)) --> Hybrid[Hybrid Search Engine]
    Hybrid --> Qdrant
    Hybrid --> FTS
    Qdrant & FTS -->|Fusion| Results[Ranked Results]
```

---

## 2. Detailed Module Explanation

### 2.1 Extraction & Chunking Modules
* **What it does**: Reads raw files and splits them into logical pieces (Knowledge Units).
* **Why we built it this way**: Blindly splitting a PDF by "every 500 words" destroys context (e.g., cutting a table in half). By using format-specific chunkers, we respect the document's true boundaries.
  * **AST Chunker (Markdown)**: Splits by Heading boundaries.
  * **Matrix Chunker (Excel)**: Splits row-by-row, keeping column headers attached.
  * **Temporal Chunker (Video/Audio)**: Splits by timestamped spoken segments and 5-second visual OCR frames.

### 2.2 Evaluation Engine (Module 3)
* **What it does**: Mathematically scores chunks as they are generated.
* **Why we built it this way**: To catch OCR garbage (e.g., `!!!@#@$`) or broken sentences *before* they poison the vector database. It assigns `parsing_fidelity` and `semantic_coherence` scores.

### 2.3 Hybrid Storage Engine
* **What it does**: Saves the data in two formats.
  * **Qdrant**: Stores numerical vectors (embeddings) for "semantic" search (e.g., searching "puppy" matches "dog").
  * **SQLite FTS5**: Stores raw text for lightning-fast keyword search (e.g., matching exactly "INV-4029").
* **Why we built it this way**: Vector search alone struggles with exact serial numbers or names. Hybrid search gives the best of both worlds.

---

## 3. Performance & Resource Characteristics

Because this system runs 100% locally, it was aggressively optimized for ultra-low memory usage and high-speed execution.

### Memory Footprint Profile

| Component | Technology | Optimization Strategy | Est. RAM Usage |
| :--- | :--- | :--- | :--- |
| **API Server** | FastAPI | Asynchronous I/O, streaming uploads. | ~100 MB |
| **Embeddings** | `fastembed` (BGE-Small) | ONNX Runtime (no heavy PyTorch dependencies). | ~300 MB |
| **Speech-to-Text** | `faster-whisper` | CTranslate2 backend, INT8 Quantization. | ~500 MB (Spikes on video) |
| **Vector DB** | Qdrant | `on_disk=True` and INT8 scalar quantization. | ~50 MB (Idling) |
| **Text Search DB** | SQLite FTS5 | Serverless, disk-backed. | < 20 MB |
| **TOTAL** | | | **~1 GB Maximum** |

*Note: A traditional approach using a local LLM (like Llama-3 8B) for extraction would require **8+ GB of RAM** minimum. Our deterministic approach uses 1/8th of the memory.*

### Time Complexity (Latency)

#### 1. Storing (Ingestion)
* **Text/Spreadsheets/MD**: Near instantaneous. (e.g., 100-page CSV takes **< 1 second**).
* **PDFs**: Bound by `PyMuPDF` rendering speed. (e.g., 50-page PDF takes **~2 seconds**).
* **Audio/Video**: Bound by STT and OCR models. (e.g., a 1-minute video takes **~5-8 seconds** depending on CPU).
* **Embedding Step**: Highly optimized by `fastembed` ONNX backend, processing hundreds of chunks per second.

#### 2. Retrieving (Search)
* **Keyword Search (SQLite)**: **~5-10 milliseconds**.
* **Vector Search (Qdrant)**: **~20-50 milliseconds** (due to HNSW indexing).
* **Total Hybrid Search Latency**: Because these run in parallel via `asyncio`, the end-user receives results in **< 100 milliseconds**.
