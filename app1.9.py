# CODE FOR WEBOT (BACKEND)


import os
import re
import gc
import json
import time
import logging
import functools
import threading
from urllib.parse import urljoin, urlparse
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Set, Tuple, Optional, Union

# Web and scraping imports
import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager

# ML imports
import numpy as np
import faiss
from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# Web framework
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# --- Setup Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

class Config:
    """Centralized configuration"""
    # Website and data storage
    WEBSITE_URL = "https://haritham.kerala.gov.in/"
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    DATA_FILE = os.path.join(DATA_DIR, "scraped_data.json")
    METADATA_FILE = os.path.join(DATA_DIR, "metadata.json")
    
    # Text processing
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 200
    
    # Retrieval
    RETRIEVAL_K = 3
    
    # Network settings
    REQUEST_TIMEOUT = 4
    SELENIUM_TIMEOUT = 2
    MAX_RETRIES = 3
    MAX_PAGES = 100
    CRAWL_DELAY = 1
    
    # Model settings
    OLLAMA_MODEL = "llama3"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    LLM_TEMPERATURE = 0.1
    LLM_NUM_PREDICT = 256
    LLM_NUM_CTX = 2048
    
    # Filtering patterns
    SKIP_PATTERNS = [
        r"\.(jpg|jpeg|png|gif|bmp|svg|webp)(\?.*)?$",  # Images
        r"\.(pdf|doc|docx|xls|xlsx|ppt|pptx|zip|rar)(\?.*)?$",  # Documents
        r"\.(css|js|map)(\?.*)?$",  # Assets
        r"/gallery/",  # Gallery pages
        r"/wp-content/uploads/",  # WordPress uploads
        r"/tag/",  # Tag pages
        r"/category/",  # Category pages
        r"/feed/",  # Feed URLs
        r"/comment-page-",  # Comment pages
        r"/wp-json/",  # WordPress API
        r"/#",  # Anchor links
    ]
    
    @classmethod
    def setup(cls):
        """Create necessary directories"""
        os.makedirs(cls.DATA_DIR, exist_ok=True)


class Timer:
    """Simple context manager for timing operations"""
    def __init__(self, name):
        self.name = name
    
    def __enter__(self):
        self.start = time.perf_counter()
        return self
    
    def __exit__(self, *args):
        duration = time.perf_counter() - self.start
        logger.info(f"[PERF] {self.name}: {duration:.3f}s")


class ModelManager:
    """Manages ML model instances"""
    _ollama_model = None
    _embedding_model = None
    _lock = threading.Lock()
    
    @classmethod
    def get_ollama_model(cls):
        with cls._lock:
            if cls._ollama_model is None:
                try:
                    cls._ollama_model = OllamaLLM(
                        model=Config.OLLAMA_MODEL, 
                        temperature=Config.LLM_TEMPERATURE, 
                        num_predict=Config.LLM_NUM_PREDICT, 
                        num_ctx=Config.LLM_NUM_CTX
                    )
                except Exception as e:
                    logger.error(f"Failed to initialize Ollama model: {e}")
                    raise
        return cls._ollama_model
    
    @classmethod
    def get_embedding_model(cls):
        with cls._lock:
            if cls._embedding_model is None:
                try:
                    cls._embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL, device="cpu")
                except Exception as e:
                    logger.error(f"Failed to initialize embedding model: {e}")
                    raise
        return cls._embedding_model


class WebCrawler:
    """Handles website crawling and content extraction"""
    
    skip_regex = re.compile("|".join(Config.SKIP_PATTERNS), re.IGNORECASE)
    
    @staticmethod
    def should_skip_url(url: str) -> bool:
        """Check if URL should be skipped based on patterns"""
        if not url:
            return True
        
        # Skip external links
        parsed_url = urlparse(url)
        if parsed_url.netloc and "kerala.gov.in" not in parsed_url.netloc:
            return True
        
        # Skip URLs matching the patterns
        if WebCrawler.skip_regex.search(url):
            return True
        
        return False
    
    @staticmethod
    def scrape_url_with_requests(url: str, retry: int = 0) -> Optional[str]:
        """Scrape URL using requests library"""
        if retry >= Config.MAX_RETRIES:
            logger.error(f"Max retries reached for {url} with Requests")
            return None
        
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml",
                "Accept-Encoding": "gzip, deflate",
            }
            
            response = requests.get(url, headers=headers, timeout=Config.REQUEST_TIMEOUT)
            response.raise_for_status()
            return response.text
        except Exception as e:
            logger.warning(f"Requests scraping attempt {retry+1} for {url} failed: {e}")
            time.sleep(1)  # Add delay between retries
            return WebCrawler.scrape_url_with_requests(url, retry+1)
    
    @staticmethod
    def scrape_url_with_selenium(url: str, timeout: int = Config.SELENIUM_TIMEOUT, retry: int = 0) -> Optional[str]:
        """Scrape URL using Selenium as fallback"""
        if retry >= Config.MAX_RETRIES:
            logger.error(f"Max retries reached for {url} with Selenium")
            return None
        
        driver = None
        try:
            chrome_options = Options()
            chrome_options.add_argument("--headless")
            chrome_options.add_argument("--disable-gpu")
            chrome_options.add_argument("--disable-extensions")
            chrome_options.add_argument("--disable-dev-shm-usage")
            chrome_options.add_argument("--no-sandbox")
            chrome_options.page_load_strategy = "eager"
            chrome_options.add_argument("--blink-settings=imagesEnabled=false")
            
            driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=chrome_options)
            driver.set_page_load_timeout(timeout)
            driver.get(url)
            time.sleep(timeout)
            html = driver.page_source
            return html
        except Exception as e:
            logger.warning(f"Selenium scraping attempt {retry+1} for {url} failed: {e}")
            time.sleep(1)  # Add delay between retries
            return WebCrawler.scrape_url_with_selenium(url, timeout, retry+1)
        finally:
            if driver:
                try:
                    driver.quit()
                except:
                    pass
    
    @staticmethod
    def extract_links(html: str, base_url: str) -> List[str]:
        """Extract internal links from HTML content"""
        if not html:
            return []
        
        try:
            soup = BeautifulSoup(html, "lxml")
            links = []
            
            for a_tag in soup.find_all("a", href=True):
                href = a_tag.get("href")
                # Skip empty or javascript links
                if not href or href.startswith("javascript:"):
                    continue
                    
                full_url = urljoin(base_url, href)
                
                # Normalize URL (remove fragments but preserve query parameters for PHP pages)
                parsed = urlparse(full_url)
                
                # Keep query parameters for PHP pages (important for dynamic content)
                if parsed.path.endswith('.php'):
                    normalized_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                    if parsed.query:
                        normalized_url += f"?{parsed.query}"
                else:
                    normalized_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                    normalized_url = normalized_url.rstrip("/")
                
                if not WebCrawler.should_skip_url(normalized_url):
                    links.append(normalized_url)
            
            return list(set(links))  # Remove duplicates
        except Exception as e:
            logger.error(f"Error extracting links: {e}")
            return []
    
    @staticmethod
    def extract_clean_content(html: str, url: str = "") -> str:
        """Extract and clean content from HTML"""
        if not html:
            return ""
        
        try:
            soup = BeautifulSoup(html, "lxml")
            
            # Remove tags that typically contain unwanted content
            for tag in soup(["script", "style", "meta", "noscript", "head", "header", "footer", "nav", "aside"]):
                tag.decompose()
            
            # Extract page title for better context
            title = soup.title.string if soup.title else ""
            
            # Extract text
            text = soup.get_text(separator=" ", strip=True)
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            content = "\n".join(lines)
            
            # Basic content cleaning
            content = " ".join(content.split())  # Normalize whitespace
            
            # Add page title and URL as metadata
            metadata = f"PAGE: {title}\nURL: {url}\n\n"
            
            return metadata + content
        except Exception as e:
            logger.error(f"Error cleaning HTML content for {url}: {e}")
            return ""
    
    @staticmethod
    def crawl_website() -> Dict[str, str]:
        """Crawl website and extract content from pages"""
        scraped_urls = set()  # Track scraped URLs
        all_content = {}  # Store contents keyed by URL
        urls_to_scrape = [Config.WEBSITE_URL]
        php_urls_found = 0  # Counter for PHP URLs
        
        with Timer("website_crawling"):
            # Use thread pool for parallel processing
            with ThreadPoolExecutor(max_workers=5) as executor:
                while urls_to_scrape and len(scraped_urls) < Config.MAX_PAGES:
                    url = urls_to_scrape.pop(0)
                    
                    # Skip if already scraped
                    if url in scraped_urls:
                        continue
                    
                    # Mark as scraped
                    scraped_urls.add(url)
                    
                    # Log if it's a PHP URL
                    if '.php' in url:
                        php_urls_found += 1
                        logger.info(f"Found PHP URL: {url}")
                    
                    logger.info(f"Scraping {url} ({len(scraped_urls)}/{Config.MAX_PAGES})")
                    
                    # First try with requests (faster)
                    html = WebCrawler.scrape_url_with_requests(url)
                    
                    # Fall back to Selenium if needed
                    if not html:
                        html = WebCrawler.scrape_url_with_selenium(url)
                    
                    if html:
                        # Extract and store content
                        content = WebCrawler.extract_clean_content(html, url)
                        if content and len(content.strip()) > 200:  # Only keep pages with substantial content
                            all_content[url] = content
                        
                        # Extract new links to crawl
                        links = WebCrawler.extract_links(html, url)
                        for link in links:
                            if link not in scraped_urls and link not in urls_to_scrape:
                                urls_to_scrape.append(link)
                    
                    # Respect crawl delay
                    time.sleep(Config.CRAWL_DELAY)
        
        metadata = {
            "crawl_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pages_crawled": len(scraped_urls),
            "pages_with_content": len(all_content),
            "php_urls_found": php_urls_found,
            "urls": list(all_content.keys())
        }
        
        # Save metadata
        DataManager.save_metadata(metadata)
        
        logger.info(f"Crawled {len(scraped_urls)} pages, extracted content from {len(all_content)} pages")
        logger.info(f"Found {php_urls_found} PHP URLs")
        return all_content


class DataManager:
    """Handles data persistence and loading"""
    
    @staticmethod
    def save_to_json(data: Dict[str, str]) -> bool:
        """Save scraped data to JSON file"""
        try:
            with open(Config.DATA_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved data to {Config.DATA_FILE}")
            return True
        except Exception as e:
            logger.error(f"Error saving data to file: {e}")
            return False
    
    @staticmethod
    def save_metadata(metadata: Dict) -> bool:
        """Save metadata about the crawling process"""
        try:
            with open(Config.METADATA_FILE, "w", encoding="utf-8") as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved metadata to {Config.METADATA_FILE}")
            return True
        except Exception as e:
            logger.error(f"Error saving metadata: {e}")
            return False
    
    @staticmethod
    def load_data() -> Optional[Dict[str, str]]:
        """Load data from JSON file"""
        try:
            if os.path.exists(Config.DATA_FILE):
                with open(Config.DATA_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                logger.info(f"Loaded data from {Config.DATA_FILE}")
                return data
            else:
                logger.info(f"Data file not found at {Config.DATA_FILE}")
                return None
        except Exception as e:
            logger.error(f"Error loading data from file: {e}")
            return None
    
    @staticmethod
    def load_metadata() -> Dict:
        """Load metadata about the crawling process"""
        try:
            if os.path.exists(Config.METADATA_FILE):
                with open(Config.METADATA_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return data
            else:
                return {}
        except Exception as e:
            logger.error(f"Error loading metadata: {e}")
            return {}


class TextProcessor:
    """Handles text processing operations"""
    
    @staticmethod
    def split_text_chunks(texts: Dict[str, str]) -> List[str]:
        """Split text into chunks for indexing"""
        if not texts:
            logger.warning("No text provided for chunking")
            return []
        
        try:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=Config.CHUNK_SIZE,
                chunk_overlap=Config.CHUNK_OVERLAP,
                separators=["\n\n", "\n", ".", "!", "?", ",", " "],
            )
            
            all_chunks = []
            for url, text in texts.items():
                # Add source URL to each chunk for traceability
                text_chunks = splitter.split_text(text)
                # Filter out very small chunks
                text_chunks = [chunk for chunk in text_chunks if len(chunk) > 100]
                all_chunks.extend(text_chunks)
            
            logger.info(f"Split text into {len(all_chunks)} chunks")
            return all_chunks
        except Exception as e:
            logger.error(f"Error splitting text into chunks: {e}")
            return []


class VectorStore:
    """Manages vector embeddings and search"""
    
    _index = None
    _chunks = None
    _initialized = False
    _lock = threading.Lock()
    
    @classmethod
    def is_initialized(cls) -> bool:
        return cls._initialized
    
    @classmethod
    def initialize(cls, force: bool = False) -> Tuple[Optional[faiss.Index], List[str]]:
        """Initialize vector store with chunks and embeddings"""
        with cls._lock:
            if cls._initialized and not force:
                return cls._index, cls._chunks
            
            with Timer("initialize_vector_store"):
                # Load or crawl data
                data = DataManager.load_data()
                
                if not data:
                    logger.info("No cached data found, scraping website")
                    data = WebCrawler.crawl_website()
                    
                    if data:
                        DataManager.save_to_json(data)
                    else:
                        logger.error("Failed to scrape website content")
                        return None, []
                
                # Process text into chunks
                chunks = TextProcessor.split_text_chunks(data)
                
                if not chunks:
                    logger.error("Failed to create text chunks")
                    return None, []
                
                # Create embeddings and index
                embed_model = ModelManager.get_embedding_model()
                batch_size = 32
                
                try:
                    all_embeddings = []
                    for i in range(0, len(chunks), batch_size):
                        batch = chunks[i:i+batch_size]
                        emb = embed_model.encode(batch, convert_to_numpy=True, normalize_embeddings=True)
                        all_embeddings.append(emb)
                    
                    embeddings = np.vstack(all_embeddings)
                    index = faiss.IndexFlatL2(embeddings.shape[1])
                    index.add(embeddings)
                    
                    logger.info(f"Built FAISS index with {len(chunks)} chunks")
                    
                    cls._index = index
                    cls._chunks = chunks
                    cls._initialized = True
                    
                    return cls._index, cls._chunks
                except Exception as e:
                    logger.error(f"Error building index: {e}")
                    return None, []
    
    @classmethod
    def retrieve_chunks(cls, query: str, k: int = Config.RETRIEVAL_K) -> str:
        """Retrieve relevant chunks for a query"""
        try:
            index, chunks = cls.initialize()
            
            if not index or not chunks:
                logger.error("Index or chunks not available")
                return "No context available for query"
            
            embed_model = ModelManager.get_embedding_model()
            query_embedding = embed_model.encode([query], normalize_embeddings=True)
            
            D, I = index.search(query_embedding, k=min(k, len(chunks)))
            relevant_chunks = [chunks[i] for i in I[0] if i < len(chunks)]
            
            logger.info(f"Retrieved {len(relevant_chunks)} relevant chunks for query")
            return "\n\n".join(relevant_chunks)
        except Exception as e:
            logger.error(f"Error retrieving relevant chunks: {e}")
            return "Error retrieving context"


class QASystem:
    """Handles question answering functionality"""
    
    @staticmethod
    def format_prompt(query: str, context: str) -> str:
        """Format prompt for the LLM"""
        return f"""You are an assistant helping a user based on the following website content.

Relevant Content:
{context}

Question: {query}

Answer concisely and accurately. If the provided content doesn't contain the answer,
say "I don't have information about that in my knowledge base." Always cite the page or URL
where you found the information when possible.

Answer:"""
    
    @staticmethod
    def generate_answer(query: str) -> str:
        """Generate answer to user query"""
        try:
            # Retrieve context
            context = VectorStore.retrieve_chunks(query)
            
            # Get LLM
            llm = ModelManager.get_ollama_model()
            
            # Generate response
            prompt = QASystem.format_prompt(query, context)
            response = llm.invoke(prompt)
            
            return response
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"I'm sorry, I encountered an error: {str(e)}"


# --- Flask Application ---
app = Flask(__name__, static_folder="static")
CORS(app)

@app.route("/")
def serve_frontend():
    return send_from_directory(".", "index.html")

@app.route("/ask", methods=["POST"])
def ask():
    with Timer("ask_endpoint"):
        try:
            data = request.json
            
            if not data:
                return jsonify({"error": "No data provided"}), 400
            
            query = data.get("query", "")
            
            if not query:
                return jsonify({"error": "No query provided"}), 400
            
            response = QASystem.generate_answer(query)
            
            # Periodic cleanup to manage memory
            if request.headers.get("X-Request-Count", "0").isdigit() and int(request.headers.get("X-Request-Count", "0")) % 10 == 0:
                gc.collect()
            
            return jsonify({"response": response})
        except Exception as e:
            logger.error(f"Error processing request: {e}")
            return jsonify({"error": "Server error", "details": str(e)}), 500

@app.route("/health", methods=["GET"])
def health_check():
    initialized = VectorStore.is_initialized()
    metadata = DataManager.load_metadata()
    
    return jsonify({
        "status": "healthy",
        "vectorstore_initialized": initialized,
        "metadata": metadata
    })

@app.route("/refresh", methods=["POST"])
def refresh_data():
    """Endpoint to manually refresh the scraped data and rebuild the index"""
    try:
        # Crawl website and save data
        data = WebCrawler.crawl_website()
        
        if data:
            DataManager.save_to_json(data)
            # Force reinitialization of vector store
            VectorStore.initialize(force=True)
            
            metadata = DataManager.load_metadata()
            
            return jsonify({
                "status": "success", 
                "message": "Data refreshed successfully", 
                "metadata": metadata
            })
        else:
            return jsonify({"status": "error", "message": "Failed to scrape website"}), 500
    except Exception as e:
        logger.error(f"Error refreshing data: {e}")
        return jsonify({"error": "Server error", "details": str(e)}), 500

def main():
    """Application entry point"""
    logger.info("Starting application server")
    
    # Setup configuration
    Config.setup()
    
    # Initialize data and index at startup
    with Timer("application_startup"):
        VectorStore.initialize()
    
    # Start server
    app.run(debug=True, host="0.0.0.0", port=5000)

if __name__ == "__main__":
    main()

#code developed by Austin Sajeev Abraham @austinsajeevabraham123@gmail.com
# for cdit
