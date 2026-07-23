"""
Core recommendation engine for the MovieLens (ml-latest-small) dataset.

Two complementary recommenders are provided:

- ContentRecommender: TF-IDF over each movie's genres + aggregated tags,
  used to answer free-text queries ("find movies like ...", "space adventure",
  a partial title, etc.) via cosine similarity.
- CollaborativeRecommender: matrix-factorization (Truncated SVD) over the
  user-item rating matrix, used to answer "recommend movies for user X".

Both are fast to build (seconds, on CPU, no internet/model download) so they
can be constructed once per process and cached by the Streamlit app.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).parent

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def _extract_year(title: str) -> int | None:
    match = _YEAR_RE.search(title)
    return int(match.group(1)) if match else None


@dataclass
class MovieData:
    movies: pd.DataFrame
    ratings: pd.DataFrame
    tags: pd.DataFrame
    links: pd.DataFrame


def load_data(data_dir: Path = DATA_DIR) -> MovieData:
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")
    tags = pd.read_csv(data_dir / "tags.csv")
    links = pd.read_csv(data_dir / "links.csv")

    movies["year"] = movies["title"].apply(_extract_year)
    movies["genres_list"] = movies["genres"].apply(
        lambda g: [] if g == "(no genres listed)" else g.split("|")
    )

    stats = (
        ratings.groupby("movieId")["rating"]
        .agg(avg_rating="mean", num_ratings="count")
        .reset_index()
    )
    movies = movies.merge(stats, on="movieId", how="left")
    movies["avg_rating"] = movies["avg_rating"].fillna(0.0)
    movies["num_ratings"] = movies["num_ratings"].fillna(0).astype(int)

    return MovieData(movies=movies, ratings=ratings, tags=tags, links=links)


class ContentRecommender:
    """Query-based recommender using TF-IDF over genres + tags."""

    def __init__(self, data: MovieData):
        self.data = data
        movies = data.movies

        tags_per_movie = (
            data.tags.groupby("movieId")["tag"]
            .apply(lambda t: " ".join(str(x).lower().replace(" ", "_") for x in t))
            .rename("tag_soup")
        )
        movies = movies.merge(tags_per_movie, on="movieId", how="left")
        movies["tag_soup"] = movies["tag_soup"].fillna("")

        movies["soup"] = (
            movies["genres"].str.replace("|", " ", regex=False).str.lower()
            + " "
            + movies["tag_soup"]
        )

        self.movies = movies.reset_index(drop=True)
        self._vectorizer = TfidfVectorizer(token_pattern=r"[a-zA-Z0-9_\-]+")
        self._tfidf = self._vectorizer.fit_transform(self.movies["soup"])

        self._titles = self.movies["title"].tolist()
        self._title_lookup = {t.lower(): i for i, t in enumerate(self._titles)}

    def find_title_matches(self, query: str, limit: int = 5) -> list[str]:
        """Fuzzy-match a free-text query against movie titles."""
        query_lower = query.lower().strip()
        if not query_lower:
            return []
        substring_hits = [t for t in self._titles if query_lower in t.lower()]
        if substring_hits:
            substring_hits.sort(
                key=lambda t: self.movies.loc[self._title_lookup[t.lower()], "num_ratings"],
                reverse=True,
            )
            return substring_hits[:limit]
        return difflib.get_close_matches(query, self._titles, n=limit, cutoff=0.4)

    def recommend_similar_to_title(self, title: str, top_n: int = 10) -> pd.DataFrame:
        idx = self._title_lookup.get(title.lower())
        if idx is None:
            matches = self.find_title_matches(title, limit=1)
            if not matches:
                return self.movies.iloc[0:0]
            idx = self._title_lookup[matches[0].lower()]

        sims = cosine_similarity(self._tfidf[idx], self._tfidf).flatten()
        order = np.argsort(-sims)
        order = [i for i in order if i != idx][:top_n]

        result = self.movies.iloc[order].copy()
        result["similarity"] = sims[order]
        return result

    def recommend_by_keywords(
        self, keywords: str, genres: list[str] | None = None, top_n: int = 10
    ) -> pd.DataFrame:
        """Free-text keyword query (genres, tags, themes) -> similar movies."""
        query_vec = self._vectorizer.transform([keywords.lower()])
        sims = cosine_similarity(query_vec, self._tfidf).flatten()

        candidates = self.movies.copy()
        candidates["similarity"] = sims

        if genres:
            mask = candidates["genres_list"].apply(
                lambda gl: any(g in gl for g in genres)
            )
            candidates = candidates[mask]

        candidates = candidates[candidates["similarity"] > 0]
        return candidates.sort_values("similarity", ascending=False).head(top_n)


class CollaborativeRecommender:
    """User-based recommender using Truncated SVD over the rating matrix."""

    def __init__(self, data: MovieData, n_components: int = 30):
        self.data = data
        ratings = data.ratings

        self.user_ids = ratings["userId"].unique()
        self.movie_ids = ratings["movieId"].unique()
        self._user_index = {u: i for i, u in enumerate(self.user_ids)}
        self._movie_index = {m: i for i, m in enumerate(self.movie_ids)}
        self._index_movie = {i: m for m, i in self._movie_index.items()}

        rows = ratings["userId"].map(self._user_index)
        cols = ratings["movieId"].map(self._movie_index)
        matrix = csr_matrix(
            (ratings["rating"], (rows, cols)),
            shape=(len(self.user_ids), len(self.movie_ids)),
        )
        self._matrix = matrix

        n_components = min(n_components, min(matrix.shape) - 1)
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        user_factors = self._svd.fit_transform(matrix)
        item_factors = self._svd.components_.T

        self._predicted = user_factors @ item_factors.T

    def known_user_ids(self) -> list[int]:
        return sorted(self.user_ids.tolist())

    def watched_movie_ids(self, user_id: int) -> set[int]:
        return set(
            self.data.ratings.loc[self.data.ratings["userId"] == user_id, "movieId"]
        )

    def recommend_for_user(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        if user_id not in self._user_index:
            return self.data.movies.iloc[0:0]

        u_idx = self._user_index[user_id]
        scores = self._predicted[u_idx]

        watched = self.watched_movie_ids(user_id)
        candidate_order = np.argsort(-scores)

        recs = []
        for i in candidate_order:
            movie_id = self._index_movie[i]
            if movie_id in watched:
                continue
            recs.append((movie_id, scores[i]))
            if len(recs) >= top_n:
                break

        rec_df = pd.DataFrame(recs, columns=["movieId", "predicted_score"])
        result = rec_df.merge(self.data.movies, on="movieId", how="left")
        return result

    def similar_users(self, user_id: int, top_n: int = 5) -> list[int]:
        if user_id not in self._user_index:
            return []
        u_idx = self._user_index[user_id]
        user_factors = self._svd.transform(self._matrix)
        sims = cosine_similarity([user_factors[u_idx]], user_factors).flatten()
        order = np.argsort(-sims)
        order = [i for i in order if i != u_idx][:top_n]
        return [self.user_ids[i] for i in order]


def build_engines(data_dir: Path = DATA_DIR):
    data = load_data(data_dir)
    content = ContentRecommender(data)
    collab = CollaborativeRecommender(data)
    return data, content, collab
