# Code Crawlers: financial RAG assistant

A hackathon project (2024): a React chat UI and a Flask backend that answer questions about
Sri Lanka's annual economic reports. It uses retrieval-augmented generation (RAG) over PDFs,
CSVs and web pages, stored in FAISS or Pinecone, and adds a few extra tools.

## What it can do

- **Ask questions** (`/api/answer_question`): answers from the indexed reports with GPT-4/3.5,
  Claude, Mistral, Llama 2 or Gemma (via Together), plus related images and web links.
- **Add documents** (`/api/inject_to_vector_db`): upload a PDF or CSV, or give a URL, and
  index it in FAISS or Pinecone.
- **Chat with a PDF** (`/api/chat_with_pdfs`): ask about a single uploaded PDF.
- **Fine-tune** (`/api/finetune`): start an OpenAI fine-tuning job from a JSONL file.
- **Feedback and reports** (`/api/submit_feedback`, `/api/submit_report`,
  `/api/report_generation`): save answers and turn the last few into a Word/PDF report.
- **Evaluate** (`/api/evaluation`): score the RAG answers with RAGAS.

## Layout

```
backend/        Flask API (flask_app.py) and the RAG, indexing and report modules
  config.py     all keys and paths, read from environment variables / backend/.env
  helpers.py    small request helpers (tested)
  tests/        unit tests (no API keys needed)
New folder/     React + webpack frontend (chat UI)
```

## Run it

1. Backend:
   ```bash
   cd backend
   cp .env.example .env        # then add your keys
   pip install -r requirements.txt
   python flask_app.py         # http://localhost:5000
   ```
   The answer endpoints also need the FAISS index folders (`faiss_index`, `faiss_index_new`,
   `faiss_index_chat`) that the indexing endpoint creates, or a filled Pinecone index.
2. Frontend:
   ```bash
   cd "New folder"
   npm install
   npm start
   ```

## Settings (`backend/.env`)

| Variable | Used for |
|---|---|
| `OPENAI_API_KEY` | GPT models and embeddings |
| `ANTHROPIC_API_KEY` | Claude |
| `TOGETHER_API_KEY` | Mistral, Llama 2, Gemma |
| `PINECONE_API_KEY`, `PINECONE_INDEX` | Pinecone vector store (index default `multimodal`) |
| `REPORT_DIR` | where feedback, report CSVs and generated reports go (default `backend/reports`) |

Keep keys in `backend/.env` only; it is git-ignored.

## Tests

```bash
cd backend
python -m unittest discover -s tests -v
```
