# settings for the RAG chatbot
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"          # put your PDFs / TXT / MD files here
INDEX_DIR = BASE_DIR / "vectorstore"  # FAISS index is saved here

# Embeddings (runs locally on CPU, no API key needed)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LLM served locally by Ollama  ->  `ollama pull llama3`
LLM_MODEL = "llama3"
LLM_TEMPERATURE = 0.1

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval: number of chunks passed to the LLM
TOP_K = 4

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
