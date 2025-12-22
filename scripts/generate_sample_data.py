"""
Generate sample data for testing without Kaggle downloads.

This script creates small sample datasets that mimic the structure
of BBC News and MovieLens data for testing purposes.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta


def generate_sample_news(n_articles=500):
    """Generate sample news articles."""

    categories = ['business', 'entertainment', 'politics', 'sport', 'tech']

    # Sample titles and content templates
    templates = {
        'business': [
            ('Markets surge on positive earnings', 'Stock markets showed strong performance today as major companies reported better than expected earnings...'),
            ('Tech company announces merger', 'In a major business development, two leading tech companies have announced plans to merge...'),
            ('Economic growth exceeds forecasts', 'The latest economic data shows growth rates have exceeded analyst forecasts...')
        ],
        'entertainment': [
            ('New film breaks box office records', 'The latest blockbuster has shattered box office records in its opening weekend...'),
            ('Award ceremony celebrates top talent', 'The annual awards ceremony honored outstanding achievements in film and television...'),
            ('Music festival announces lineup', 'Organizers have revealed an impressive lineup for this year\'s music festival...')
        ],
        'politics': [
            ('Government announces policy changes', 'The government has unveiled a series of policy changes aimed at addressing key issues...'),
            ('Election campaign heats up', 'As election day approaches, campaign activities have intensified across the country...'),
            ('International summit concludes', 'World leaders have concluded their summit with agreements on several key issues...')
        ],
        'sport': [
            ('Championship finals approach', 'Teams are preparing for the highly anticipated championship finals this weekend...'),
            ('Athlete breaks world record', 'In a stunning performance, an athlete has set a new world record...'),
            ('Team secures playoff position', 'After a hard-fought season, the team has secured their position in the playoffs...')
        ],
        'tech': [
            ('New AI breakthrough announced', 'Researchers have announced a significant breakthrough in artificial intelligence technology...'),
            ('Smartphone maker unveils latest model', 'The leading smartphone manufacturer has unveiled its latest flagship device...'),
            ('Cybersecurity threat detected', 'Security experts have identified and neutralized a major cybersecurity threat...')
        ]
    }

    articles = []
    base_date = datetime(2024, 1, 1)

    for i in range(n_articles):
        category = np.random.choice(categories)
        title_template, content_template = np.random.choice(templates[category])

        # Add variation to titles and content
        variation = np.random.randint(1, 100)
        title = f"{title_template} - Update {variation}"
        content = f"{content_template} According to reports from industry sources, this development represents a significant milestone. Experts believe this will have far-reaching implications for the sector. Further details are expected to emerge in the coming days. Stakeholders have expressed optimism about the outcome."

        # Random date within the year
        days_offset = np.random.randint(0, 365)
        pub_date = (base_date + timedelta(days=days_offset)).strftime('%Y-%m-%d')

        articles.append({
            'title': title,
            'description': content[:150] + '...',
            'content': content,
            'category': category,
            'published_date': pub_date,
            'url': f'https://example.com/article/{i}',
        })

    return pd.DataFrame(articles)


def generate_sample_movies():
    """Generate sample movie data."""

    genres = ['Action', 'Adventure', 'Animation', 'Comedy', 'Crime', 'Documentary',
              'Drama', 'Fantasy', 'Horror', 'Musical', 'Mystery', 'Romance',
              'Sci-Fi', 'Thriller', 'War', 'Western']

    # Sample movie titles
    movie_templates = [
        'The Last Adventure', 'Dark Shadows', 'City Lights', 'Beyond Tomorrow',
        'Silent Echo', 'Rising Sun', 'Hidden Truth', 'Frozen Time',
        'Eternal Quest', 'Lost Horizon', 'Midnight Runner', 'Storm Warning',
        'Golden Hour', 'Silver Lining', 'Broken Arrow', 'Wild Heart'
    ]

    movies = []
    for i in range(1, 1683):  # MovieLens has 1682 movies
        title_base = np.random.choice(movie_templates)
        year = np.random.randint(1970, 2024)
        title = f"{title_base} Part {i % 5 + 1} ({year})"

        # Random genres (1-3 per movie)
        num_genres = np.random.randint(1, 4)
        movie_genres = np.random.choice(genres, size=num_genres, replace=False).tolist()

        movies.append({
            'movie_id': i,
            'title': title,
            'year': year,
            'genres': movie_genres
        })

    return pd.DataFrame(movies)


def generate_sample_ratings(n_users=943, n_movies=1682):
    """Generate sample user ratings."""

    ratings = []
    rating_id = 1

    for user_id in range(1, n_users + 1):
        # Each user rates 20-200 movies
        n_ratings = np.random.randint(20, 200)

        # Random movies
        rated_movies = np.random.choice(range(1, n_movies + 1), size=n_ratings, replace=False)

        for movie_id in rated_movies:
            # Rating between 1-5
            rating = np.random.randint(1, 6)
            timestamp = int(datetime.now().timestamp())

            ratings.append({
                'user_id': user_id,
                'movie_id': movie_id,
                'rating': rating,
                'timestamp': timestamp
            })
            rating_id += 1

    return pd.DataFrame(ratings)


def save_movielens_format(movies_df, ratings_df, output_dir):
    """Save in MovieLens 100K format."""

    # u.item format: movie_id | title | release_date | video_release_date | imdb_url | genres...
    genres_list = ['unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
                   'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
                   'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']

    with open(output_dir / 'u.item', 'w', encoding='latin-1') as f:
        for _, movie in movies_df.iterrows():
            # Genre binary vector
            genre_vector = [1 if g in movie['genres'] else 0 for g in genres_list]

            line = f"{movie['movie_id']}|{movie['title']}|||https://imdb.com/{movie['movie_id']}"
            line += '|' + '|'.join(map(str, genre_vector))
            f.write(line + '\n')

    # u.data format: user_id, movie_id, rating, timestamp (tab-separated)
    with open(output_dir / 'u.data', 'w') as f:
        for _, rating in ratings_df.iterrows():
            f.write(f"{rating['user_id']}\t{rating['movie_id']}\t{rating['rating']}\t{rating['timestamp']}\n")

    print(f"✓ Saved MovieLens format files to {output_dir}")


def main():
    """Generate all sample datasets."""

    print("=" * 60)
    print("Generating Sample Datasets")
    print("=" * 60)

    # Create directories
    news_dir = Path("data/raw/news")
    movies_dir = Path("data/raw/movies")
    news_dir.mkdir(parents=True, exist_ok=True)
    movies_dir.mkdir(parents=True, exist_ok=True)

    # Generate BBC News data
    print("\nGenerating BBC News dataset...")
    news_df = generate_sample_news(n_articles=500)
    news_path = news_dir / "bbc_news.csv"
    news_df.to_csv(news_path, index=False)
    print(f"✓ Saved {len(news_df)} articles to {news_path}")

    print("\nCategory distribution:")
    print(news_df['category'].value_counts())

    # Generate MovieLens data
    print("\n" + "=" * 60)
    print("Generating MovieLens dataset...")
    movies_df = generate_sample_movies()
    ratings_df = generate_sample_ratings()

    save_movielens_format(movies_df, ratings_df, movies_dir)

    print(f"✓ Generated {len(movies_df)} movies")
    print(f"✓ Generated {len(ratings_df)} ratings")
    print(f"✓ Average ratings per user: {len(ratings_df) / 943:.1f}")

    # Summary
    print("\n" + "=" * 60)
    print("✓ Sample datasets generated successfully!")
    print("=" * 60)
    print("\nGenerated files:")
    print(f"  - {news_path}")
    print(f"  - {movies_dir / 'u.item'}")
    print(f"  - {movies_dir / 'u.data'}")
    print("\nYou can now run the notebooks with this sample data!")
    print("=" * 60)


if __name__ == "__main__":
    main()
