# 📂 Project 6: Multi-Source RAG System

**A Universal Data Ingestion Pipeline capable of querying across PDFs, YouTube Videos, and Websites simultaneously.**

### 🚀 Concept
This project solves the "Data Fragmentation" problem. Instead of searching separately through textbooks (PDFs), video tutorials (YouTube), and documentation (Web), this system normalizes all three formats into a single **Unified Vector Database**. It allows users to ask *one* question and receive an answer that synthesizes information from all sources with precise citations.

### ⚙️ Technical Architecture
* **The Adapter Pattern:** Implements a smart routing function that detects input types (File vs. URL) and dispatches them to specialized extractors:
    * `PyPDFLoader` for documents.
    * `YoutubeLoader` for video transcripts.
    * `WebBaseLoader` for HTML content.
* **Data Normalization:** Converts heterogeneous inputs (timestamps, page numbers, URLs) into a standardized `Document` object format for consistent chunking and embedding.
* **Source Attribution:** Preserves metadata lineage during the embedding process, enabling the LLM to cite specific sources (e.g., *"Found in the video at 05:30"*).

### 🛠️ Tech Stack
* **LangChain:** Orchestration and Loading Adapters.
* **ChromaDB:** Vector Storage (Multi-source collection).
* **OpenAI API:** Embeddings (`text-embedding-3-small`) & Generation (`gpt-4o-mini`).
* **YouTube Transcript API:** For extracting text from videos.

### 🧠 Key Learning Outcome
Demonstrates mastery of **Production Data Pipelines**. It moves beyond simple "chat with PDF" scripts by decoupling the *Data Source* from the *Retrieval Logic*, a mandatory requirement for building scalable Enterprise AI platforms.