"""
BGE-M3 Embedding Wrapper using Ollama.

This module provides a convenient interface for generating embeddings
using the BGE-M3 model served through Ollama.

Note: Ollama's BGE-M3 implementation currently only provides dense embeddings
through the standard API. For sparse vectors (hybrid search), consider using
FastEmbed with SPLADE model.
"""

import requests
import time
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
        timeout: int = 120,
        max_retries: int = 3,
        retry_delay: float = 1.0
    ):
        """
        Initialize the BGE-M3 embedder.

        Args:
            ollama_host: URL of the Ollama API server
            model: Name of the model to use (default: bge-m3)
            timeout: Request timeout in seconds
            max_retries: Maximum number of retries for failed requests
            retry_delay: Initial delay between retries in seconds (exponential backoff)
        """
        self.ollama_host = ollama_host
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.embedding_dim = BGE_M3_DIMENSION

    def get_dense_embedding(self, text: str) -> List[float]:
        """
        Generate a dense embedding for a single text with retry logic.

        Args:
            text: Input text to embed

        Returns:
            List of floats representing the dense embedding

        Raises:
            RuntimeError: If the API request fails after all retries
        """
        last_error = None

        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    f"{self.ollama_host}/api/embed",
                    json={
                        "model": self.model,
                        "input": text
                    },
                    timeout=self.timeout
                )
                response.raise_for_status()
                # The API returns embeddings array even for single input
                embedding = response.json()["embeddings"][0]

                # Validate embedding dimension
                if len(embedding) != self.embedding_dim:
                    print(f"Warning: Expected embedding dimension {self.embedding_dim}, got {len(embedding)}")

                return embedding

            except requests.RequestException as e:
                last_error = e

                # Check if it's a 503 (service unavailable) or timeout
                if isinstance(e, requests.HTTPError) and e.response.status_code == 503:
                    if attempt < self.max_retries - 1:
                        # Exponential backoff: 1s, 2s, 4s, etc.
                        delay = self.retry_delay * (2 ** attempt)
                        time.sleep(delay)
                        continue
                elif isinstance(e, requests.Timeout):
                    if attempt < self.max_retries - 1:
                        delay = self.retry_delay * (2 ** attempt)
                        time.sleep(delay)
                        continue

                # For other errors or last attempt, raise immediately
                raise RuntimeError(f"Failed to generate embedding: {e}")

        # If we exhausted all retries
        raise RuntimeError(f"Failed to generate embedding after {self.max_retries} attempts: {last_error}")

    def get_dense_embeddings_batch(
        self,
        texts: List[str],
        batch_size: int = 50,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Generate dense embeddings for multiple texts using batch API.

        Args:
            texts: List of input texts to embed
            batch_size: Number of texts to process in each batch request (default 50)
            show_progress: Whether to display a progress bar

        Returns:
            List of embeddings, one for each input text
        """
        all_embeddings = []
        num_batches = (len(texts) + batch_size - 1) // batch_size

        # Create progress bar
        pbar = tqdm(total=len(texts), desc="Generating embeddings") if show_progress else None

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(texts))
            batch_texts = texts[start_idx:end_idx]

            # Try to embed the batch with retry logic
            for attempt in range(self.max_retries):
                try:
                    response = requests.post(
                        f"{self.ollama_host}/api/embed",
                        json={
                            "model": self.model,
                            "input": batch_texts  # Array of texts for batch embedding
                        },
                        timeout=self.timeout
                    )
                    response.raise_for_status()
                    batch_embeddings = response.json()["embeddings"]

                    # Validate we got the right number of embeddings
                    if len(batch_embeddings) != len(batch_texts):
                        raise RuntimeError(
                            f"Expected {len(batch_texts)} embeddings, got {len(batch_embeddings)}"
                        )

                    all_embeddings.extend(batch_embeddings)

                    if pbar:
                        pbar.update(len(batch_texts))

                    break  # Success, exit retry loop

                except requests.RequestException as e:
                    if attempt < self.max_retries - 1:
                        # Retry with exponential backoff for 503 or timeout
                        if (isinstance(e, requests.HTTPError) and e.response.status_code == 503) or \
                           isinstance(e, requests.Timeout):
                            delay = self.retry_delay * (2 ** attempt)
                            if pbar:
                                pbar.write(f"Batch {batch_idx+1}/{num_batches} failed, retrying in {delay}s...")
                            time.sleep(delay)
                            continue

                    # Failed after all retries, use zero vectors for this batch
                    print(f"\nError embedding batch {batch_idx+1}/{num_batches}: {e}")
                    print(f"Using zero vectors for {len(batch_texts)} texts")
                    all_embeddings.extend([[0.0] * self.embedding_dim] * len(batch_texts))

                    if pbar:
                        pbar.update(len(batch_texts))
                    break

        if pbar:
            pbar.close()

        return all_embeddings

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
