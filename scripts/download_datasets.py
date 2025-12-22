"""
Dataset download script for Qdrant showcase project.

This script downloads the required datasets from Kaggle:
- BBC News dataset for RAG demonstration
- MovieLens 100K dataset for recommendation system

Prerequisites:
- Kaggle API credentials configured (~/.kaggle/kaggle.json)
- Accept dataset terms on Kaggle website
"""

import os
import sys
from pathlib import Path

try:
    import kaggle
except ImportError:
    print("Error: kaggle package not installed.")
    print("Install with: uv pip install kaggle")
    sys.exit(1)


def download_bbc_news():
    """Download BBC News dataset from Kaggle."""
    dataset_path = "gpreda/bbc-news"
    download_dir = Path("./data/raw/news")
    download_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Downloading BBC News dataset: {dataset_path}")
    print("=" * 60)

    try:
        kaggle.api.dataset_download_files(
            dataset_path,
            path=download_dir,
            unzip=True
        )
        print(f"\n✓ BBC News dataset downloaded to {download_dir}")

        # List downloaded files
        files = list(download_dir.glob("*"))
        print(f"\nDownloaded files:")
        for file in files:
            print(f"  - {file.name}")

    except Exception as e:
        print(f"\n✗ Error downloading BBC News dataset: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure Kaggle API credentials are configured (~/.kaggle/kaggle.json)")
        print("2. Accept dataset terms at https://www.kaggle.com/datasets/gpreda/bbc-news")
        sys.exit(1)


def download_movielens():
    """Download MovieLens 100K dataset from Kaggle."""
    dataset_path = "prajitdatta/movielens-100k-dataset"
    download_dir = Path("./data/raw/movies")
    download_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"Downloading MovieLens 100K dataset: {dataset_path}")
    print("=" * 60)

    try:
        kaggle.api.dataset_download_files(
            dataset_path,
            path=download_dir,
            unzip=True
        )
        print(f"\n✓ MovieLens dataset downloaded to {download_dir}")

        # List downloaded files
        files = list(download_dir.glob("*"))
        print(f"\nDownloaded files:")
        for file in files:
            print(f"  - {file.name}")

    except Exception as e:
        print(f"\n✗ Error downloading MovieLens dataset: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure Kaggle API credentials are configured (~/.kaggle/kaggle.json)")
        print("2. Accept dataset terms at https://www.kaggle.com/datasets/prajitdatta/movielens-100k-dataset")
        sys.exit(1)


def main():
    """Download all required datasets."""
    print("\n🎯 Qdrant Showcase Dataset Downloader")
    print("=" * 60)

    # Check if Kaggle API is configured
    kaggle_config = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_config.exists():
        print("\n⚠️  Kaggle API credentials not found!")
        print(f"Expected location: {kaggle_config}")
        print("\nSetup instructions:")
        print("1. Go to https://www.kaggle.com/settings/account")
        print("2. Scroll to 'API' section and click 'Create New Token'")
        print("3. Move downloaded kaggle.json to ~/.kaggle/")
        print("4. Run: chmod 600 ~/.kaggle/kaggle.json")
        sys.exit(1)

    # Download datasets
    download_bbc_news()
    download_movielens()

    print("\n" + "=" * 60)
    print("✓ All datasets downloaded successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Process data using the notebooks")
    print("2. Generate embeddings with BGE-M3")
    print("3. Index into Qdrant collections")
    print()


if __name__ == "__main__":
    main()
