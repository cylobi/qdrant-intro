"""
BGE-M3 Embedding Wrapper using Ollama.

This module provides a convenient interface for generating embeddings
using the BGE-M3 model served through Ollama.

Note: Ollama's BGE-M3 implementation currently only provides dense embeddings
through the standard API. For sparse vectors (hybrid search), consider using
FastEmbed with SPLADE model.
"""

import requests
from typing import List, Optional, Union
from tqdm import tqdm

from src.config import OLLAMA_HOST, OLLAMA_MODEL, BGE_M3_DIMENSION


class BGE_M3_Embedder:
    """
    Wrapper for BGE-M3 embeddings via Ollama.

    Provides methods for generating dense embeddings for text,
    with support for batch processing and progress tracking.
    """

    def __init__(
        self,
        ollama_host: str = OLLAMA_HOST,
        model: str = OLLAMA_MODEL,
        timeout: int = 60
    ):
        """
        Initialize the BGE-M3 embedder.

        Args:
            ollama_host: URL of the Ollama API server
            model: Name of the model to use (default: bge-m3)
            timeout: Request timeout in seconds
        """
        self.ollama_host = ollama_host
        self.model = model
        self.timeout = timeout
        self.embedding_dim = BGE_M3_DIMENSION

    def get_dense_embedding(self, text: str) -> List[float]:
        """
        Generate a dense embedding for a single text.

        Args:
            text: Input text to embed

        Returns:
            List of floats representing the dense embedding

        Raises:
            requests.RequestException: If the API request fails
        """
        try:
            response = requests.post(
                f"{self.ollama_host}/api/embeddings",
                json={
                    "model": self.model,
                    "prompt": text
                },
                timeout=self.timeout
            )
            response.raise_for_status()
            embedding = response.json()["embedding"]

            # Validate embedding dimension
            if len(embedding) != self.embedding_dim:
                print(f"Warning: Expected embedding dimension {self.embedding_dim}, got {len(embedding)}")

            return embedding

        except requests.RequestException as e:
            raise RuntimeError(f"Failed to generate embedding: {e}")

    def get_dense_embeddings_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Generate dense embeddings for multiple texts.

        Args:
            texts: List of input texts to embed
            batch_size: Number of texts to process at once (not used for Ollama, kept for API compatibility)
            show_progress: Whether to display a progress bar

        Returns:
            List of embeddings, one for each input text
        """
        embeddings = []

        iterator = tqdm(texts, desc="Generating embeddings") if show_progress else texts

        for text in iterator:
            try:
                embedding = self.get_dense_embedding(text)
                embeddings.append(embedding)
            except Exception as e:
                print(f"Error embedding text: {text[:50]}... - {e}")
                # Return zero vector as fallback
                embeddings.append([0.0] * self.embedding_dim)

        return embeddings

    def test_connection(self) -> bool:
        """
        Test connection to Ollama server and model availability.

        Returns:
            True if connection successful and model available, False otherwise
        """
        try:
            # Test with a simple text
            test_text = "This is a test."
            embedding = self.get_dense_embedding(test_text)

            print(f"✓ Connection successful!")
            print(f"✓ Model: {self.model}")
            print(f"✓ Embedding dimension: {len(embedding)}")
            print(f"✓ Sample embedding (first 5 values): {embedding[:5]}")

            return True

        except Exception as e:
            print(f"✗ Connection failed: {e}")
            print(f"\nTroubleshooting:")
            print(f"1. Ensure Ollama container is running: docker ps | grep ollama")
            print(f"2. Ensure BGE-M3 model is installed: docker exec ollama-intro ollama list")
            print(f"3. Check Ollama host: {self.ollama_host}")

            return False

    def get_embedding_stats(self, embeddings: List[List[float]]) -> dict:
        """
        Get statistics about a set of embeddings.

        Args:
            embeddings: List of embedding vectors

        Returns:
            Dictionary with statistics
        """
        import numpy as np

        embeddings_array = np.array(embeddings)

        stats = {
            "count": len(embeddings),
            "dimension": embeddings_array.shape[1] if len(embeddings) > 0 else 0,
            "mean_norm": np.linalg.norm(embeddings_array, axis=1).mean() if len(embeddings) > 0 else 0,
            "std_norm": np.linalg.norm(embeddings_array, axis=1).std() if len(embeddings) > 0 else 0,
        }

        return stats


def main():
    """Test the BGE-M3 embedder."""
    print("=" * 60)
    print("BGE-M3 Embedder Test")
    print("=" * 60)

    embedder = BGE_M3_Embedder()

    # Test connection
    if not embedder.test_connection():
        return

    # Test batch embedding
    print("\n" + "=" * 60)
    print("Testing batch embedding...")
    print("=" * 60)

    test_texts = [
        "Artificial intelligence is transforming healthcare.",
        "Vector databases enable semantic search.",
        "Qdrant provides fast similarity search.",
    ]

    embeddings = embedder.get_dense_embeddings_batch(test_texts)

    print(f"\nGenerated {len(embeddings)} embeddings")

    # Get statistics
    stats = embedder.get_embedding_stats(embeddings)
    print(f"\nEmbedding Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
