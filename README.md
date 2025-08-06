# Fast Document Query System 

A powerful **FastAPI-based Question Answering System** that extracts content from `.pdf` or `.docx` files via URL, chunks the text, embeds it using **Cohere**, performs semantic search with **FAISS**, and answers queries using a **Cohere LLM**.

---

## Features

- Token-based Authentication
- PDF and DOCX Document Extraction
- Text Chunking with Overlap
- Embedding using Cohere's `embed-english-v3.0`
- Fast Vector Search with FAISS
- Answer Generation using `command-r-plus` (Cohere)
- Caching for Improved Speed
- Simple REST API (Swagger included)

---

## Example Use Case

Upload a document URL and ask up to 20 questions:

```json
POST /hackrx/run
Authorization: Bearer <your-token>

{
  "documents": "https://example.com/sample.pdf",
  "questions": [
    "What is the main topic?",
    "Who are the key people mentioned?"
  ]
}
