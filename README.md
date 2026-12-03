# DocuMind AI

DocuMind AI is a document question-answering application built with Retrieval-Augmented Generation (RAG).

## Features

- Upload PDF and TXT documents
- Extract text and split it into overlapping chunks
- Generate local text embeddings with Sentence Transformers
- Store and search embeddings with ChromaDB
- Generate answers with Anthropic Claude using retrieved document context
- Return source filenames, page numbers, and excerpts
- List and delete indexed documents
- FastAPI Swagger documentation

## Requirements

- Python 3.11+
- An Anthropic API key for generated answers

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Anthropic API key to `.env`:

```env
ANTHROPIC_API_KEY=your_actual_key
```

Never commit `.env` or expose your API key.

## Run

```bash
uvicorn app.main:app --reload
```

Open:

- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/api/v1/health

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome |
| GET | `/api/v1/health` | Health check |
| POST | `/api/v1/documents/upload` | Upload PDF/TXT |
| GET | `/api/v1/documents` | List uploaded documents |
| DELETE | `/api/v1/documents/{document_id}` | Delete a document |
| POST | `/api/v1/chat/ask` | Ask a question using RAG |

## Ask request

```json
{
  "question": "What does this document say about RAG?",
  "top_k": 4
}
```

## Storage

Uploaded files and the persistent ChromaDB database are stored under `storage/`.
This directory is intentionally excluded from Git.

## Current limitations

- Scanned PDFs require OCR, which is not included yet.
- This MVP does not yet include user accounts or per-user document isolation.
- Generated answers require a configured Anthropic API key.
- The initial manifest is a simple JSON file; a relational database can replace it as the project grows.
