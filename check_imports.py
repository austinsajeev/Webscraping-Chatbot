try:
    print("Importing standard libs...")
    import os, re, gc, json, time, logging, functools, threading
    from urllib.parse import urljoin, urlparse
    from concurrent.futures import ThreadPoolExecutor
    print("Standard libs OK")

    print("Importing requests/bs4...")
    import requests
    from bs4 import BeautifulSoup
    print("requests/bs4 OK")

    print("Importing selenium...")
    from selenium import webdriver
    print("selenium OK")

    print("Importing numpy/faiss...")
    import numpy as np
    import faiss
    print("numpy/faiss OK")

    print("Importing langchain/ollama...")
    from langchain_ollama import OllamaLLM
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    print("langchain/ollama OK")

    print("Importing sentence_transformers...")
    from sentence_transformers import SentenceTransformer
    print("sentence_transformers OK")

    print("Importing flask...")
    from flask import Flask, request, jsonify, send_from_directory
    from flask_cors import CORS
    print("flask OK")

except Exception as e:
    print(f"IMPORT ERROR: {e}")
