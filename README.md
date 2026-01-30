# Webscraping Chatbot

## Objective
The main objective of this project is to provide a seamless chatbot experience where you **just give the link of a website and instantly it works as a chatbot for that website without any pre-training**.

## How It Works
This application scrapes the provided website content, processes the text into chunks, and uses advanced vector embeddings to create a knowledge base. You can then ask questions, and the chatbot will provide accurate answers based on the website's content using Retrieval-Augmented Generation (RAG).

## Features
- **Instant Setup**: No model training required. Works directly with the website content.
- **Web Scraping**: Utilizes `requests` and `selenium` for robust content extraction.
- **Intelligent Search**: Uses `FAISS` for efficient vector similarity search.
- **LLM Integration**: Powered by `Ollama` and `Langchain` for natural language understanding and response generation.
- **Backend**: Built with Flask.

## Prerequisites
- Python 3.8+
- Ollama installed and running (with `llama3` model)
- Chrome browser (for Selenium)

## Installation
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python app1.9.py
   ```
