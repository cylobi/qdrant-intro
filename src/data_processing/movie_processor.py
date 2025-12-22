"""
Movie Data Processor for Recommendation System Demonstration.

This module handles loading, preprocessing, and preparing MovieLens data
for indexing in Qdrant using sparse vectors for collaborative filtering.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from scipy.sparse import csr_matrix
from collections import defaultdict

from src.config import MOVIES_RAW_DIR, MOVIES_PROCESSED_DIR


class MovieProcessor:
    """
    Processor for MovieLens dataset.

    Handles loading ratings and movie metadata, creating user-item matrices,
    and preparing sparse vectors for collaborative filtering in Qdrant.
    """

    def __init__(self, raw_dir: Path = MOVIES_RAW_DIR, processed_dir: Path = MOVIES_PROCESSED_DIR):
        """
        Initialize the movie processor.

        Args:
            raw_dir: Directory containing raw MovieLens data files
            processed_dir: Directory for saving processed data
        """
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.ratings_df = None
        self.movies_df = None
        self.users_df = None

    def load_ratings(self, filename: str = "u.data", separator: str = "\t") -> pd.DataFrame:
        """
        Load MovieLens ratings data.

        The u.data file contains: user_id, movie_id, rating, timestamp

        Args:
            filename: Name of the ratings file
            separator: Field separator (tab for MovieLens 100K)

        Returns:
            DataFrame with ratings
        """
        file_path = self.raw_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Ratings file not found: {file_path}\n"
                f"Please run: python scripts/download_datasets.py"
            )

        print(f"Loading ratings from {file_path}...")

        # MovieLens 100K format: user_id, movie_id, rating, timestamp
        self.ratings_df = pd.read_csv(
            file_path,
            sep=separator,
            names=['user_id', 'movie_id', 'rating', 'timestamp'],
            engine='python'
        )

        print(f"✓ Loaded {len(self.ratings_df)} ratings")
        print(f"  Users: {self.ratings_df['user_id'].nunique()}")
        print(f"  Movies: {self.ratings_df['movie_id'].nunique()}")
        print(f"  Rating range: {self.ratings_df['rating'].min()} - {self.ratings_df['rating'].max()}")

        return self.ratings_df

    def load_movies(self, filename: str = "u.item", encoding: str = 'latin-1') -> pd.DataFrame:
        """
        Load MovieLens movie metadata.

        The u.item file contains: movie_id, title, release_date, ..., genres

        Args:
            filename: Name of the movies file
            encoding: File encoding

        Returns:
            DataFrame with movie metadata
        """
        file_path = self.raw_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"Movies file not found: {file_path}")

        print(f"\nLoading movies from {file_path}...")

        # MovieLens 100K has 24 columns (movie info + 19 genre columns)
        # We'll focus on the first few columns
        column_names = [
            'movie_id', 'title', 'release_date', 'video_release_date', 'imdb_url'
        ]
        # Add genre columns
        genres = [
            'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
            'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
            'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
        ]
        column_names.extend(genres)

        self.movies_df = pd.read_csv(
            file_path,
            sep='|',
            names=column_names,
            encoding=encoding,
            engine='python'
        )

        # Extract year from title (format: "Movie Title (YEAR)")
        self.movies_df['year'] = self.movies_df['title'].str.extract(r'\((\d{4})\)').astype(float)

        # Create genre list for each movie
        self.movies_df['genres_list'] = self.movies_df[genres].apply(
            lambda x: [genre for genre, val in x.items() if val == 1], axis=1
        )

        print(f"✓ Loaded {len(self.movies_df)} movies")

        return self.movies_df

    def create_user_item_matrix(self, normalize: bool = True) -> Dict[int, Dict[int, float]]:
        """
        Create user-item rating matrix.

        Args:
            normalize: Whether to normalize ratings to 0-1 range

        Returns:
            Dictionary mapping user_id -> {movie_id: rating}
        """
        if self.ratings_df is None:
            raise ValueError("No ratings loaded. Call load_ratings() first.")

        print("\nCreating user-item matrix...")

        user_ratings = defaultdict(dict)

        for _, row in self.ratings_df.iterrows():
            user_id = row['user_id']
            movie_id = row['movie_id']
            rating = row['rating']

            # Normalize rating to 0-1 if requested
            if normalize:
                rating = (rating - 1) / 4  # Assuming 1-5 scale -> 0-1

            user_ratings[user_id][movie_id] = rating

        print(f"✓ Created matrix for {len(user_ratings)} users")

        return dict(user_ratings)

    def generate_sparse_vectors(
        self,
        user_ratings: Dict[int, Dict[int, float]]
    ) -> List[Dict]:
        """
        Generate sparse vectors in Qdrant format.

        Args:
            user_ratings: Dictionary mapping user_id -> {movie_id: rating}

        Returns:
            List of dictionaries with user data and sparse vectors
        """
        print("\nGenerating sparse vectors for Qdrant...")

        sparse_vectors = []

        for user_id, ratings in user_ratings.items():
            # Convert to sparse vector format
            # Convert numpy types to Python native types for Pydantic compatibility
            indices = [int(movie_id) for movie_id in ratings.keys()]
            values = [float(rating) for rating in ratings.values()]

            # Prepare payload
            payload = {
                'user_id': int(user_id),
                'num_ratings': len(ratings),
                'avg_rating': float(np.mean(values)) if values else 0.0,
            }

            sparse_vectors.append({
                'id': int(user_id),
                'sparse_vector': {
                    'indices': indices,
                    'values': values
                },
                'payload': payload
            })

        print(f"✓ Generated {len(sparse_vectors)} sparse vectors")

        return sparse_vectors

    def get_user_statistics(self, user_ratings: Dict[int, Dict[int, float]]) -> Dict:
        """
        Get statistics about user ratings.

        Args:
            user_ratings: Dictionary mapping user_id -> {movie_id: rating}

        Returns:
            Dictionary with statistics
        """
        num_ratings = [len(ratings) for ratings in user_ratings.values()]
        avg_ratings = [np.mean(list(ratings.values())) for ratings in user_ratings.values()]

        stats = {
            'num_users': len(user_ratings),
            'total_ratings': sum(num_ratings),
            'avg_ratings_per_user': np.mean(num_ratings),
            'median_ratings_per_user': np.median(num_ratings),
            'avg_rating_value': np.mean(avg_ratings),
        }

        return stats

    def get_movie_by_id(self, movie_id: int) -> Optional[Dict]:
        """
        Get movie information by ID.

        Args:
            movie_id: Movie ID

        Returns:
            Dictionary with movie information
        """
        if self.movies_df is None:
            raise ValueError("No movies loaded. Call load_movies() first.")

        movie = self.movies_df[self.movies_df['movie_id'] == movie_id]

        if len(movie) == 0:
            return None

        movie = movie.iloc[0]

        return {
            'movie_id': movie['movie_id'],
            'title': movie['title'],
            'year': movie['year'],
            'genres': movie['genres_list'],
            'imdb_url': movie.get('imdb_url', '')
        }

    def get_random_user_profile(self, min_ratings: int = 20) -> Tuple[int, Dict[int, float]]:
        """
        Get a random user profile with sufficient ratings.

        Args:
            min_ratings: Minimum number of ratings required

        Returns:
            Tuple of (user_id, ratings_dict)
        """
        if self.ratings_df is None:
            raise ValueError("No ratings loaded. Call load_ratings() first.")

        # Find users with enough ratings
        user_counts = self.ratings_df['user_id'].value_counts()
        eligible_users = user_counts[user_counts >= min_ratings].index

        if len(eligible_users) == 0:
            raise ValueError(f"No users found with at least {min_ratings} ratings")

        # Select random user
        user_id = np.random.choice(eligible_users)

        # Get their ratings
        user_ratings_df = self.ratings_df[self.ratings_df['user_id'] == user_id]
        ratings = {row['movie_id']: row['rating'] for _, row in user_ratings_df.iterrows()}

        return user_id, ratings

    def prepare_movie_metadata_for_indexing(self) -> List[Dict]:
        """
        Prepare movie metadata for indexing (for content-based recommendations).

        Returns:
            List of dictionaries with movie text and payload
        """
        if self.movies_df is None:
            raise ValueError("No movies loaded. Call load_movies() first.")

        print("\nPreparing movie metadata for indexing...")

        movies = []

        for _, row in self.movies_df.iterrows():
            # Create text representation for embedding
            genres_str = ', '.join(row['genres_list']) if row['genres_list'] else 'unknown'
            text = f"{row['title']} - Genres: {genres_str}"

            # Payload
            payload = {
                'movie_id': row['movie_id'],
                'title': row['title'],
                'year': row['year'] if pd.notna(row['year']) else 0,
                'genres': row['genres_list'],
            }

            if pd.notna(row.get('imdb_url')):
                payload['imdb_url'] = row['imdb_url']

            movies.append({
                'text': text,
                'payload': payload
            })

        print(f"✓ Prepared {len(movies)} movies")

        return movies


def main():
    """Example usage of the MovieProcessor."""
    print("=" * 60)
    print("Movie Processor Example")
    print("=" * 60)

    # Initialize processor
    processor = MovieProcessor()

    # Load data
    try:
        processor.load_ratings()
        processor.load_movies()
    except FileNotFoundError as e:
        print(f"\n{e}")
        return

    # Create user-item matrix
    user_ratings = processor.create_user_item_matrix(normalize=True)

    # Get statistics
    stats = processor.get_user_statistics(user_ratings)
    print("\n" + "=" * 60)
    print("Dataset Statistics:")
    print("=" * 60)
    for key, value in stats.items():
        print(f"{key}: {value}")

    # Generate sparse vectors
    sparse_vectors = processor.generate_sparse_vectors(user_ratings)
    print(f"\n✓ Ready to index {len(sparse_vectors)} user profiles into Qdrant")

    # Example: Get a random user profile
    user_id, ratings = processor.get_random_user_profile()
    print(f"\nRandom user {user_id} has rated {len(ratings)} movies")

    # Show some rated movies
    print(f"\nSample of rated movies:")
    for movie_id in list(ratings.keys())[:5]:
        movie_info = processor.get_movie_by_id(movie_id)
        if movie_info:
            print(f"  - {movie_info['title']} (Rating: {ratings[movie_id]})")


if __name__ == "__main__":
    main()
