# Movie Recommendation (Query-Based)

A Streamlit app that recommends movies from the [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/) dataset using two complementary engines:

- **Content-based search** — TF-IDF over each movie's genres + user tags, matched via cosine similarity. Handles free-text queries: a movie title, a genre, or a theme (e.g. `"heist thriller"`).
- **Collaborative filtering** — Truncated SVD over the user-item ratings matrix, used to generate personalized picks for a given user ID.

Both engines build in seconds on CPU with no external model downloads.

## Project structure

```
Query_Based/
├── app.py                              # Streamlit UI
├── recommender.py                      # ContentRecommender + CollaborativeRecommender
├── requirements.txt
├── movies.csv, ratings.csv, links.csv, tags.csv   # MovieLens ml-latest-small data
├── movie_recommendation_pytrans.ipynb  # exploratory notebook
└── README.txt                          # MovieLens dataset license/citation
```

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/parth1764/movie-recommendation-query-based.git
cd movie-recommendation-query-based/Query_Based

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

This opens the app in your browser (default `http://localhost:8501`). It has three tabs:

- **Search / Query** — type a title, genre, or theme; optionally filter by genre.
- **Recommend for a User** — pick one of the dataset's 610 user IDs to get personalized recommendations based on that user's rating history.
- **Explore Dataset** — genre and ratings distributions, top-rated movies.

## Dataset

MovieLens `ml-latest-small`: 100,836 ratings and 3,683 tag applications across 9,742 movies from 610 users. See `Query_Based/README.txt` for the full license and citation.
