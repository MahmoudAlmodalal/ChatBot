# Bilingual Support Chatbot

A FastAPI demo that answers Arabic and English support questions using documentation indexed in ChromaDB. The browser chat shows source links for retrieved excerpts. DeepSeek generates the answer from those excerpts.

## Run locally

Use Python 3.11 in a virtual environment. Install the dependencies and copy the example configuration:

```sh
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `DEEPSEEK_API_KEY` in your local environment or `.env` before asking a question. Do not commit your key. Set `START_URL` to documentation you are allowed to index and review the crawler limits before running it. Retrieved excerpts and questions are sent to the configured model service when answering; use public or otherwise authorized material.

```sh
python scraper.py
python load_data.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. `GET /health` returns the indexed document count. `POST /ask` takes a JSON object with `question` and an optional `k` (1–10). An empty index returns a setup message; the embedding model is initialized only when needed.

## Offline tests

```sh
python -m unittest discover -s tests -v
```

The tests substitute ChromaDB and the embedding model in memory. They do not call DeepSeek, download model weights, or crawl a website. This is a local demo, not a hardened public service.
