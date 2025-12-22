"""
Configuration module for Qdrant showcase project.

Centralizes all configuration constants including:
- File paths
- Qdrant connection settings
- Ollama connection settings
- Collection names
- Model parameters
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"

# News data paths
NEWS_RAW_DIR = RAW_DATA_DIR / "news"
NEWS_PROCESSED_DIR = PROCESSED_DATA_DIR / "news"

# Movie data paths
MOVIES_RAW_DIR = RAW_DATA_DIR / "movies"
MOVIES_PROCESSED_DIR = PROCESSED_DATA_DIR / "movies"

# Qdrant configuration
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
QDRANT_URL = f"http://{QDRANT_HOST}:{QDRANT_PORT}"
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", None)

# Ollama configuration
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "bge-m3")

# Collection names
NEWS_COLLECTION = os.getenv("NEWS_COLLECTION", "news_articles")
MOVIES_USERS_COLLECTION = os.getenv("MOVIES_USERS_COLLECTION", "movielens_users")
MOVIES_METADATA_COLLECTION = os.getenv("MOVIES_METADATA_COLLECTION", "movies_metadata")

# Model parameters
BGE_M3_DIMENSION = 1024  # Dense vector dimension for BGE-M3

# Demo parameters (for classroom presentation)
DEMO_NEWS_SAMPLE_SIZE = 1000  # Number of news articles to use in demo
DEMO_BATCH_SIZE = 100  # Batch size for embedding generation and indexing
DEMO_TOP_K = 10  # Number of search results to return

# Distance metrics
DISTANCE_METRIC = "Cosine"  # Cosine, Euclidean, or Dot

# Quantization settings
QUANTIZATION_TYPE = "int8"  # int8 or binary
QUANTIZATION_ALWAYS_RAM = True  # Keep quantized vectors in RAM


def ensure_directories():
    """Create all necessary directories if they don't exist."""
    directories = [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SNAPSHOTS_DIR,
        NEWS_RAW_DIR,
        NEWS_PROCESSED_DIR,
        MOVIES_RAW_DIR,
        MOVIES_PROCESSED_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def print_config():
    """Print current configuration (useful for debugging)."""
    print("=" * 60)
    print("Qdrant Showcase Configuration")
    print("=" * 60)
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"\nQdrant:")
    print(f"  URL: {QDRANT_URL}")
    print(f"  API Key: {'Set' if QDRANT_API_KEY else 'Not set'}")
    print(f"\nOllama:")
    print(f"  Host: {OLLAMA_HOST}")
    print(f"  Model: {OLLAMA_MODEL}")
    print(f"\nCollections:")
    print(f"  News: {NEWS_COLLECTION}")
    print(f"  Movie Users: {MOVIES_USERS_COLLECTION}")
    print(f"  Movie Metadata: {MOVIES_METADATA_COLLECTION}")
    print(f"\nModel Parameters:")
    print(f"  BGE-M3 Dimension: {BGE_M3_DIMENSION}")
    print(f"  Distance Metric: {DISTANCE_METRIC}")
    print(f"\nDemo Parameters:")
    print(f"  Sample Size: {DEMO_NEWS_SAMPLE_SIZE}")
    print(f"  Batch Size: {DEMO_BATCH_SIZE}")
    print(f"  Top K Results: {DEMO_TOP_K}")
    print("=" * 60)


if __name__ == "__main__":
    ensure_directories()
    print_config()
