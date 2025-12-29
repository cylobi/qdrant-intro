"""
News Data Processor for RAG Demonstration.

This module handles loading, preprocessing, and preparing BBC News articles
for indexing in Qdrant.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

from src.config import NEWS_RAW_DIR, NEWS_PROCESSED_DIR, DEMO_NEWS_SAMPLE_SIZE


class NewsProcessor:
    """
    Processor for BBC News dataset.

    Handles loading raw data, cleaning, sampling, and preparing
    articles for embedding and indexing in Qdrant.
    """

    def __init__(self, raw_dir: Path = NEWS_RAW_DIR, processed_dir: Path = NEWS_PROCESSED_DIR):
        """
        Initialize the news processor.

        Args:
            raw_dir: Directory containing raw news data files
            processed_dir: Directory for saving processed data
        """
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.df = None

    def load_raw_data(self, filename: str = "bbc_news.csv") -> pd.DataFrame:
        """
        Load raw BBC News data from CSV.

        Args:
            filename: Name of the CSV file

        Returns:
            DataFrame with raw news data
        """
        file_path = self.raw_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Data file not found: {file_path}\n"
                f"Please run: python scripts/download_datasets.py"
            )

        print(f"Loading data from {file_path}...")
        self.df = pd.read_csv(file_path)

        print(f"✓ Loaded {len(self.df)} articles")
        print(f"\nColumns: {list(self.df.columns)}")
        print(f"\nSample row:")
        print(self.df.iloc[0])

        return self.df

    def clean_data(self) -> pd.DataFrame:
        """
        Clean the news data.

        - Remove duplicates
        - Handle missing values
        - Clean text fields
        - Standardize formats

        Returns:
            Cleaned DataFrame
        """
        if self.df is None:
            raise ValueError("No data loaded. Call load_raw_data() first.")

        print("\nCleaning data...")
        initial_count = len(self.df)

        # Remove duplicates
        self.df = self.df.drop_duplicates(subset=['title'], keep='first')
        print(f"  Removed {initial_count - len(self.df)} duplicates")

        # Remove rows with missing critical fields
        # Use 'description' as the main content field (BBC News dataset)
        self.df = self.df.dropna(subset=['title', 'description'])
        print(f"  Removed rows with missing title/description")

        # Clean text fields
        for col in ['title', 'description']:
            if col in self.df.columns:
                self.df[col] = self.df[col].str.strip()

        # Rename pubDate to published_date for consistency
        if 'pubDate' in self.df.columns:
            self.df['published_date'] = self.df['pubDate']

        # Add word count based on description
        self.df['word_count'] = self.df['description'].str.split().str.len()

        # Add content column as alias to description for compatibility
        self.df['content'] = self.df['description']

        # Extract category from URL (BBC News URLs: /news/{category}-{id})
        if 'link' in self.df.columns:
            # Extract category from URL pattern
            self.df['category'] = self.df['link'].str.extract(r'/news/([a-z-]+)-\d+')[0]

            # Map categories to simpler, more consistent names
            # Keep first part of hyphenated categories (e.g., "world-europe" -> "world")
            def simplify_category(cat):
                if pd.isna(cat):
                    return 'news'

                # Get first part if hyphenated
                first_part = cat.split('-')[0]

                # Map to standard categories
                category_map = {
                    'world': 'world',
                    'uk': 'uk',
                    'business': 'business',
                    'sport': 'sports',
                    'entertainment': 'entertainment',
                    'technology': 'tech',
                    'science': 'science',
                    'health': 'health',
                    'education': 'education',
                    'politics': 'politics'
                }

                return category_map.get(first_part, 'news')

            self.df['category'] = self.df['category'].apply(simplify_category)

            print(f"  Extracted categories from URLs")
            print(f"  Categories found: {self.df['category'].value_counts().to_dict()}")

        print(f"✓ Cleaned data: {len(self.df)} articles remaining")

        return self.df

    def sample_articles(self, n: int = DEMO_NEWS_SAMPLE_SIZE, random_state: int = 42) -> pd.DataFrame:
        """
        Sample articles for demo purposes.

        Args:
            n: Number of articles to sample
            random_state: Random seed for reproducibility

        Returns:
            Sampled DataFrame
        """
        if self.df is None:
            raise ValueError("No data loaded. Call load_raw_data() first.")

        if len(self.df) <= n:
            print(f"Dataset has {len(self.df)} articles, keeping all")
            return self.df

        # Stratified sampling by category if possible
        if 'category' in self.df.columns:
            self.df = self.df.groupby('category', group_keys=False).apply(
                lambda x: x.sample(min(len(x), n // self.df['category'].nunique() + 50), random_state=random_state)
            ).reset_index(drop=True)

            # If we have more than n, sample again
            if len(self.df) > n:
                self.df = self.df.sample(n=n, random_state=random_state).reset_index(drop=True)
        else:
            self.df = self.df.sample(n=n, random_state=random_state).reset_index(drop=True)

        print(f"✓ Sampled {len(self.df)} articles")

        if 'category' in self.df.columns:
            print(f"\nCategory distribution:")
            print(self.df['category'].value_counts())

        return self.df

    def prepare_for_indexing(self, text_field: str = 'content') -> List[Dict]:
        """
        Prepare articles for indexing in Qdrant.

        Args:
            text_field: Field to use for embedding generation

        Returns:
            List of dictionaries with text and payload
        """
        if self.df is None:
            raise ValueError("No data loaded. Call load_raw_data() first.")

        print(f"\nPreparing {len(self.df)} articles for indexing...")

        articles = []

        for idx, row in self.df.iterrows():
            # Text for embedding
            text = row[text_field]

            # Payload for Qdrant
            payload = {
                'id': idx,
                'title': row['title'],
                'content': str(row['content'])[:1000] if pd.notna(row.get('content')) else '',  # Truncate for payload
                'word_count': row.get('word_count', 0)
            }

            # Add category if available (from sample data), otherwise use 'news'
            if 'category' in row and pd.notna(row['category']):
                payload['category'] = row['category']
            else:
                payload['category'] = 'news'  # Default category for BBC News

            # Add published date
            if 'published_date' in row and pd.notna(row['published_date']):
                payload['published_date'] = str(row['published_date'])
            else:
                payload['published_date'] = "2024-01-01"

            # Add URL from 'link' column (BBC News dataset)
            if 'link' in row and pd.notna(row['link']):
                payload['url'] = row['link']
            elif 'url' in row and pd.notna(row['url']):
                payload['url'] = row['url']

            # Add description if different from content
            if 'description' in row and pd.notna(row['description']) and row.get('description') != row.get('content'):
                payload['description'] = str(row['description'])[:500]

            articles.append({
                'text': text,
                'payload': payload
            })

        print(f"✓ Prepared {len(articles)} articles")

        return articles

    def save_processed(self, filename: str = "processed_news.csv") -> None:
        """
        Save processed data to CSV.

        Args:
            filename: Name of the output file
        """
        if self.df is None:
            raise ValueError("No data to save")

        output_path = self.processed_dir / filename
        self.df.to_csv(output_path, index=False)

        print(f"✓ Saved processed data to {output_path}")

    def get_statistics(self) -> Dict:
        """
        Get statistics about the dataset.

        Returns:
            Dictionary with dataset statistics
        """
        if self.df is None:
            raise ValueError("No data loaded")

        stats = {
            'total_articles': len(self.df),
            'avg_word_count': self.df['word_count'].mean() if 'word_count' in self.df.columns else 0,
            'median_word_count': self.df['word_count'].median() if 'word_count' in self.df.columns else 0,
        }

        if 'category' in self.df.columns:
            stats['categories'] = self.df['category'].value_counts().to_dict()
            stats['num_categories'] = self.df['category'].nunique()

        return stats


def main():
    """Example usage of the NewsProcessor."""
    print("=" * 60)
    print("News Processor Example")
    print("=" * 60)

    # Initialize processor
    processor = NewsProcessor()

    # Load data
    try:
        processor.load_raw_data()
    except FileNotFoundError as e:
        print(f"\n{e}")
        return

    # Clean data
    processor.clean_data()

    # Sample for demo
    processor.sample_articles(n=100)

    # Get statistics
    stats = processor.get_statistics()
    print("\n" + "=" * 60)
    print("Dataset Statistics:")
    print("=" * 60)
    for key, value in stats.items():
        print(f"{key}: {value}")

    # Prepare for indexing
    articles = processor.prepare_for_indexing()
    print(f"\n✓ Ready to index {len(articles)} articles into Qdrant")

    # Save processed data
    processor.save_processed()


if __name__ == "__main__":
    main()
