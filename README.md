# 🤖 Webscraping Chatbot — Instant AI Chatbot for Any Website

> **Give it a link. It becomes a chatbot. No training. No setup. Just one click.**

[![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-black?style=flat-square&logo=flask)](https://flask.palletsprojects.com/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20LLaMA3-orange?style=flat-square)](https://ollama.com/)
[![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-green?style=flat-square)](https://faiss.ai/)
[![LangChain](https://img.shields.io/badge/Framework-LangChain-purple?style=flat-square)](https://www.langchain.com/)

---

## 🚀 What Is This?

**Webscraping Chatbot** is a zero-training, plug-and-play AI chatbot system. You provide the URL of **any website**, and within moments, you have a fully functional chatbot that can answer questions about that website's content — powered by a local LLM running entirely on your machine.

No API keys. No cloud costs. No model fine-tuning. Just a URL and a click.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| ⚡ **Instant Setup** | No model training or pre-configuration required |
| 🕷️ **Smart Web Crawling** | Crawls up to 100 pages automatically, following internal links |
| 🔁 **Dual Scraping Engine** | Uses `requests` first, falls back to `Selenium` for JS-heavy pages |
| 🧠 **RAG-Powered Answers** | Retrieval-Augmented Generation for accurate, source-grounded replies |
| 📦 **Local LLM** | Runs on your own machine via Ollama — fully private |
| 🔍 **FAISS Vector Search** | Lightning-fast semantic similarity search over scraped content |
| 💾 **Smart Caching** | Scraped data is saved locally — no re-crawling on restarts |
| 🔄 **One-Click Refresh** | Endpoint to re-scrape and rebuild the knowledge base anytime |
| 🌐 **Clean Chat UI** | Beautiful built-in web interface served at `localhost:5000` |

---

## 🧠 How It Works — Step by Step

```
 User provides URL
       │
       ▼
 ┌─────────────────┐
 │  Web Crawler    │  ◄─ Crawls up to 100 internal pages
 │  (requests +    │     Follows links automatically
 │   Selenium)     │     Skips images, CSS, JS, feeds
 └────────┬────────┘
          │ Raw HTML
          ▼
 ┌─────────────────┐
 │ Content Cleaner │  ◄─ BeautifulSoup removes nav, headers,
 │ (BeautifulSoup) │     footers, scripts, styles
 └────────┬────────┘
          │ Clean Text
          ▼
 ┌─────────────────┐
 │  Text Chunker   │  ◄─ Splits into 800-char chunks
 │  (LangChain)    │     with 200-char overlap
 └────────┬────────┘
          │ Text Chunks
          ▼
 ┌─────────────────┐
 │ Embedding Model │  ◄─ all-MiniLM-L6-v2 converts each
 │ (Sentence       │     chunk into a vector (384 dims)
 │  Transformers)  │
 └────────┬────────┘
          │ Vector Embeddings
          ▼
 ┌─────────────────┐
 │  FAISS Index    │  ◄─ Stores all vectors for fast
 │  (Vector DB)    │     L2 similarity search
 └─────────────────┘

         ─── Now the chatbot is ready! ───

 User asks a question
       │
       ▼
 ┌─────────────────┐
 │ Query Embedding │  ◄─ Same model encodes the question
 └────────┬────────┘
          │
          ▼
 ┌─────────────────┐
 │  FAISS Search   │  ◄─ Finds top-3 most relevant chunks
 └────────┬────────┘
          │ Relevant Context
          ▼
 ┌─────────────────┐
 │  LLaMA3 (Ollama)│  ◄─ Generates a grounded, accurate
 │  RAG Prompt     │     answer from the retrieved context
 └────────┬────────┘
          │ Answer
          ▼
      Chat UI
```

---

## 🏗️ Architecture Overview

The application is composed of **6 core modules**, all inside `app1.9.py`:

### 1. `WebCrawler` — The Scraping Engine
- Starts from the provided root URL and discovers all internal links
- Uses **`requests`** (fast, lightweight) as the primary scraper
- Falls back to **Selenium** (headless Chrome) for JavaScript-rendered pages
- Respects a 1-second crawl delay to avoid being blocked
- Filters out irrelevant URLs: images, PDFs, CSS/JS files, gallery pages, WordPress feeds, etc.
- Caps crawl at **100 pages** to keep it fast and manageable

### 2. `DataManager` — Persistence Layer
- Saves all scraped content to `data/scraped_data.json`
- Saves crawl metadata (date, page count, URLs) to `data/metadata.json`
- On restart, loads cached data instead of re-crawling — saving time

### 3. `TextProcessor` — Content Chunker
- Splits long page content into **800-character chunks** with a **200-character overlap**
- Overlap ensures context is not lost at chunk boundaries
- Uses LangChain's `RecursiveCharacterTextSplitter` with smart separators (`\n\n`, `.`, `?`, etc.)

### 4. `ModelManager` — ML Model Hub
- Lazily initializes the **SentenceTransformer** embedding model (`all-MiniLM-L6-v2`)
- Lazily initializes the **Ollama LLaMA3** LLM
- Thread-safe singleton pattern — models are loaded once and reused

### 5. `VectorStore` — Semantic Search Engine
- Encodes all text chunks into **384-dimensional vectors**
- Stores them in a **FAISS flat L2 index**
- At query time: encodes the question, searches FAISS for top-3 matching chunks
- Retrieved chunks form the **context** for the LLM

### 6. `QASystem` — Answer Generator
- Combines the retrieved context and user question into a structured prompt
- Sends prompt to LLaMA3 via Ollama
- Returns a concise, accurate answer grounded in the website's content

---

## 🖥️ Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.8+, Flask, Flask-CORS |
| **Web Scraping** | `requests`, `BeautifulSoup4`, `Selenium`, `webdriver-manager` |
| **Text Processing** | LangChain `RecursiveCharacterTextSplitter` |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **Vector Search** | `FAISS` (Facebook AI Similarity Search) |
| **LLM** | `Ollama` running `LLaMA3` locally |
| **Frontend** | Vanilla HTML + CSS + JavaScript (`index.html`) |

---

## 📋 Prerequisites

Before you begin, make sure you have the following installed:

- **Python 3.8+**
- **[Ollama](https://ollama.com/)** — local LLM runner
- **Google Chrome** — for Selenium fallback scraping
- **Git** (optional, for cloning)

---

## 🛠️ Installation & Setup

### Step 1 — Clone the repository

```bash
git clone https://github.com/austinsajeev/Webscraping-Chatbot.git
cd Webscraping-Chatbot
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Install and start Ollama with LLaMA3

```bash
# Install Ollama from https://ollama.com/download
# Then pull the LLaMA3 model:
ollama pull llama3

# Start Ollama server (runs in background):
ollama serve
```

### Step 5 — Configure your target website

Open `app1.9.py` and update the `WEBSITE_URL` in the `Config` class:

```python
class Config:
    WEBSITE_URL = "https://your-target-website.com/"  # ← Change this
```

### Step 6 — Run the application

```bash
python app1.9.py
```

### Step 7 — Open the chatbot

Visit **[http://localhost:5000](http://localhost:5000)** in your browser.

The first launch will automatically scrape the configured website, build the vector index, and prepare the chatbot. **Subsequent launches use cached data for instant startup.**

---

## 💬 Using the Chatbot

1. Open `http://localhost:5000`
2. The chatbot is already loaded with knowledge from your configured website
3. Type any question about the website's content and hit **Send**
4. Get accurate, source-grounded answers instantly!

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the chat UI (`index.html`) |
| `POST` | `/ask` | Submit a question, get an answer |
| `GET` | `/health` | Check server and vector store status |
| `POST` | `/refresh` | Re-scrape the website and rebuild the index |

### Example — Ask a question

```bash
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What services does this website offer?"}'
```

**Response:**
```json
{
  "response": "Based on the website content, the following services are offered: ..."
}
```

### Example — Refresh/re-scrape data

```bash
curl -X POST http://localhost:5000/refresh
```

---

## ⚙️ Configuration Reference

All tunable parameters are centralized in the `Config` class inside `app1.9.py`:

| Parameter | Default | Description |
|---|---|---|
| `WEBSITE_URL` | `https://haritham.kerala.gov.in/` | Target website to scrape |
| `MAX_PAGES` | `100` | Maximum pages to crawl |
| `CHUNK_SIZE` | `800` | Characters per text chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `RETRIEVAL_K` | `3` | Number of chunks retrieved per query |
| `REQUEST_TIMEOUT` | `4s` | Timeout for HTTP requests |
| `SELENIUM_TIMEOUT` | `2s` | Timeout for Selenium page loads |
| `MAX_RETRIES` | `3` | Retry attempts per URL |
| `CRAWL_DELAY` | `1s` | Delay between page requests |
| `OLLAMA_MODEL` | `llama3` | Ollama model name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `LLM_TEMPERATURE` | `0.1` | LLM creativity (lower = more factual) |

---

## 📁 Project Structure

```
Webscraping-Chatbot/
│
├── app1.9.py           # Main backend — all logic (crawler, RAG, Flask API)
├── index.html          # Frontend chat UI (served by Flask)
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignore rules
│
└── data/               # Auto-generated at runtime
    ├── scraped_data.json   # Cached website content (by URL)
    └── metadata.json       # Crawl stats (date, page count, URLs)
```

---

## 🔒 Privacy & Local-First Design

This project is designed to run **100% locally**:
- The LLM (LLaMA3) runs on your machine via Ollama — no data is sent to any cloud
- Scraped content is stored locally in the `data/` folder
- No API keys are required
- Your conversations never leave your device

---

## 🐛 Troubleshooting

| Issue | Solution |
|---|---|
| `Connection refused` on Ollama | Run `ollama serve` and ensure `llama3` is pulled |
| Chrome/Selenium error | Ensure Google Chrome is installed; `webdriver-manager` handles the driver automatically |
| Empty responses | Check `data/metadata.json` to verify pages were crawled successfully |
| Slow first startup | Normal — scraping + embedding 100 pages takes a few minutes on first run |
| `FAISS` import error | Install with `pip install faiss-cpu` (not `faiss`) |

---

## 👤 Author

**Austin Sajeev Abraham**
- GitHub: [@austinsajeev](https://github.com/austinsajeev)
- Email: austinsajeevabraham123@gmail.com

---

## 📄 License

This project is open-source. Feel free to fork, modify, and build upon it.

---

> *Built with ❤️ for CDIT — Center for Development of Imaging Technology*
