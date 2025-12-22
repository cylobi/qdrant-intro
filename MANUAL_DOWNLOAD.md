# Manual Dataset Download Instructions

If the Kaggle API script doesn't work, follow these steps to download datasets manually.

## BBC News Dataset

1. Go to: https://www.kaggle.com/datasets/gpreda/bbc-news
2. Click "Download" button (requires Kaggle login)
3. Extract the downloaded zip file
4. Find the CSV file (likely named `bbc_news.csv`)
5. Move it to: `data/raw/news/bbc_news.csv`

```bash
# Create directory if needed
mkdir -p data/raw/news

# Move the file (adjust path as needed)
mv ~/Downloads/bbc_news.csv data/raw/news/
```

## MovieLens 100K Dataset

1. Go to: https://www.kaggle.com/datasets/prajitdatta/movielens-100k-dataset
2. Click "Download" button
3. Extract the downloaded zip file
4. You should see files like: `u.data`, `u.item`, `u.user`, etc.
5. Move all files to: `data/raw/movies/`

```bash
# Create directory if needed
mkdir -p data/raw/movies

# Move all MovieLens files (adjust path as needed)
mv ~/Downloads/movielens-100k-dataset/* data/raw/movies/
```

## Verify Files

After manual download, verify the files are in place:

```bash
ls -lh data/raw/news/
# Should show: bbc_news.csv

ls -lh data/raw/movies/
# Should show: u.data, u.item, u.user, etc.
```

## Alternative: Use Sample Data

If you're having trouble downloading datasets, I can create a script to generate sample data for testing:

```bash
python scripts/generate_sample_data.py
```

This will create small sample datasets so you can still run through the notebooks.
