"""
Qdrant Helper Utilities.

This module provides convenient functions for working with Qdrant,
including collection management, indexing, and search operations.
"""

from typing import List, Dict, Optional, Any
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Distance, VectorParams
from tqdm import tqdm
import numpy as np

from src.config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    BGE_M3_DIMENSION,
    DISTANCE_METRIC,
    DEMO_BATCH_SIZE
)


def get_qdrant_client() -> QdrantClient:
    """
    Create and return a Qdrant client instance.

    Returns:
        Configured QdrantClient instance
    """
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=60
    )
    return client


def create_news_collection(
    client: QdrantClient,
    collection_name: str,
    dimension: int = BGE_M3_DIMENSION,
    with_quantization: bool = False
) -> None:
    """
    Create a collection for news articles with dense vectors.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection to create
        dimension: Dimension of the dense vectors
        with_quantization: Whether to enable scalar quantization
    """
    # Determine distance metric
    distance = Distance.COSINE if DISTANCE_METRIC == "Cosine" else Distance.EUCLIDEAN

    # Create collection
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=dimension,
            distance=distance,
            on_disk=False  # Keep in RAM for demo
        ),
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=10000,
        ),
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                quantile=0.99,
                always_ram=True,
            ),
        ) if with_quantization else None,
    )

    print(f"✓ Created collection: {collection_name}")

    # Create payload indexes for filtering
    client.create_payload_index(
        collection_name=collection_name,
        field_name="category",
        field_schema=models.PayloadSchemaType.KEYWORD
    )
    print(f"✓ Created index on 'category' field")

    client.create_payload_index(
        collection_name=collection_name,
        field_name="published_date",
        field_schema=models.PayloadSchemaType.KEYWORD  # Using KEYWORD instead of DATETIME for compatibility
    )
    print(f"✓ Created index on 'published_date' field")


def create_movies_collection(
    client: QdrantClient,
    collection_name: str
) -> None:
    """
    Create a collection for movie recommendations with sparse vectors.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection to create
    """
    client.create_collection(
        collection_name=collection_name,
        vectors_config={},  # No dense vectors
        sparse_vectors_config={
            "ratings": models.SparseVectorParams(
                index=models.SparseIndexParams()
            )
        },
    )

    print(f"✓ Created collection: {collection_name}")

    # Create payload indexes
    client.create_payload_index(
        collection_name=collection_name,
        field_name="user_id",
        field_schema=models.PayloadSchemaType.INTEGER
    )
    print(f"✓ Created index on 'user_id' field")


def upload_points_batch(
    client: QdrantClient,
    collection_name: str,
    points: List[models.PointStruct],
    batch_size: int = DEMO_BATCH_SIZE,
    show_progress: bool = True
) -> None:
    """
    Upload points to a collection in batches.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection
        points: List of points to upload
        batch_size: Size of each batch
        show_progress: Whether to show progress bar
    """
    total_batches = (len(points) + batch_size - 1) // batch_size

    iterator = range(0, len(points), batch_size)
    if show_progress:
        iterator = tqdm(iterator, total=total_batches, desc="Uploading points")

    for i in iterator:
        batch = points[i:i + batch_size]
        client.upsert(
            collection_name=collection_name,
            points=batch
        )

    print(f"✓ Uploaded {len(points)} points to {collection_name}")


def search_similar(
    client: QdrantClient,
    collection_name: str,
    query_vector: List[float],
    top_k: int = 10,
    filters: Optional[models.Filter] = None
) -> List[models.ScoredPoint]:
    """
    Search for similar points in a collection.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection
        query_vector: Query vector for similarity search
        top_k: Number of results to return
        filters: Optional filters to apply

    Returns:
        List of scored points
    """
    results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        query_filter=filters,
        with_payload=True
    ).points

    return results


def search_sparse_similar(
    client: QdrantClient,
    collection_name: str,
    query_indices: List[int],
    query_values: List[float],
    top_k: int = 10,
    filters: Optional[models.Filter] = None,
    using: str = "ratings"
) -> List[models.ScoredPoint]:
    """
    Search for similar points using sparse vectors.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection
        query_indices: Sparse vector indices
        query_values: Sparse vector values
        top_k: Number of results to return
        filters: Optional filters to apply
        using: Name of the sparse vector to use

    Returns:
        List of scored points
    """
    results = client.query_points(
        collection_name=collection_name,
        query=models.SparseVector(
            indices=query_indices,
            values=query_values
        ),
        using=using,
        limit=top_k,
        query_filter=filters,
        with_payload=True
    ).points

    return results


def recommend_points(
    client: QdrantClient,
    collection_name: str,
    positive: List[int],
    negative: Optional[List[int]] = None,
    top_k: int = 10,
    filters: Optional[models.Filter] = None,
    using: str = "ratings"  # For sparse vectors
) -> List[models.ScoredPoint]:
    """
    Get recommendations based on positive and negative examples.

    This is a workaround implementation since the recommend API has changed.
    For sparse vectors, we retrieve the positive examples and aggregate them.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection
        positive: List of point IDs to use as positive examples
        negative: List of point IDs to use as negative examples
        top_k: Number of results to return
        filters: Optional filters to apply
        using: Name of the vector to use (for sparse vectors)

    Returns:
        List of recommended points
    """
    # Retrieve positive example vectors
    # Convert to Python ints to avoid Pydantic validation errors with numpy types
    positive_ids = [int(pid) for pid in positive[:10]]

    positive_points = client.retrieve(
        collection_name=collection_name,
        ids=positive_ids,
        with_vectors=[using]
    )

    # Aggregate sparse vectors from positive examples
    aggregated_indices = {}

    for point in positive_points:
        if hasattr(point, 'vector') and point.vector and using in point.vector:
            sparse_vec = point.vector[using]
            for idx, val in zip(sparse_vec.indices, sparse_vec.values):
                if idx not in aggregated_indices:
                    aggregated_indices[idx] = []
                aggregated_indices[idx].append(val)

    # Average the values for each index
    query_indices = list(aggregated_indices.keys())
    query_values = [np.mean(vals) for vals in aggregated_indices.values()]

    # Perform sparse vector search
    results = search_sparse_similar(
        client,
        collection_name,
        query_indices=query_indices,
        query_values=query_values,
        top_k=top_k + len(positive),  # Get extra to filter out positive examples
        filters=filters,
        using=using
    )

    # Filter out the positive examples themselves
    filtered_results = [r for r in results if r.id not in positive]

    return filtered_results[:top_k]


def get_collection_info(client: QdrantClient, collection_name: str) -> Dict[str, Any]:
    """
    Get information about a collection.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection

    Returns:
        Dictionary with collection information
    """
    info = client.get_collection(collection_name)

    result = {
        "name": collection_name,
        "points_count": info.points_count,
        "status": info.status,
    }

    # Add optional attributes if they exist
    if hasattr(info, 'vectors_count'):
        result["vectors_count"] = info.vectors_count
    if hasattr(info, 'indexed_vectors_count'):
        result["indexed_vectors_count"] = info.indexed_vectors_count

    return result


def delete_collection(client: QdrantClient, collection_name: str) -> None:
    """
    Delete a collection.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection to delete
    """
    client.delete_collection(collection_name)
    print(f"✓ Deleted collection: {collection_name}")


def create_snapshot(
    client: QdrantClient,
    collection_name: str,
    wait: bool = True
) -> str:
    """
    Create a snapshot of a collection.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection
        wait: Whether to wait for snapshot creation to complete

    Returns:
        Snapshot name
    """
    snapshot = client.create_snapshot(
        collection_name=collection_name,
        wait=wait
    )

    snapshot_name = snapshot.name
    print(f"✓ Created snapshot: {snapshot_name}")

    return snapshot_name


def list_snapshots(client: QdrantClient, collection_name: str) -> List[str]:
    """
    List all snapshots for a collection.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection

    Returns:
        List of snapshot names
    """
    snapshots = client.list_snapshots(collection_name)
    return [s.name for s in snapshots]


def test_connection() -> bool:
    """
    Test connection to Qdrant server.

    Returns:
        True if connection successful, False otherwise
    """
    try:
        client = get_qdrant_client()
        collections = client.get_collections()

        print("✓ Connection to Qdrant successful!")
        print(f"✓ URL: {QDRANT_URL}")
        print(f"✓ Collections: {len(collections.collections)}")

        if collections.collections:
            print("\nExisting collections:")
            for col in collections.collections:
                print(f"  - {col.name}")

        return True

    except Exception as e:
        print(f"✗ Connection to Qdrant failed: {e}")
        print(f"\nTroubleshooting:")
        print(f"1. Ensure Qdrant container is running: docker ps | grep qdrant")
        print(f"2. Check Qdrant URL: {QDRANT_URL}")
        print(f"3. Access dashboard: {QDRANT_URL}/dashboard")

        return False


if __name__ == "__main__":
    print("=" * 60)
    print("Qdrant Connection Test")
    print("=" * 60)
    test_connection()
