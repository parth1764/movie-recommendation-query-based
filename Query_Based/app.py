"""Streamlit frontend for the query-based movie recommender.

Run with:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from recommender import build_engines

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

ALL_GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


@st.cache_resource(show_spinner="Loading MovieLens data and building recommenders...")
def get_engines():
    return build_engines()


def render_results(df: pd.DataFrame, score_col: str, score_label: str):
    if df.empty:
        st.info("No matches found. Try a different query or fewer genre filters.")
        return

    display = df.copy()
    display[score_label] = display[score_col].round(3)
    display["avg_rating"] = display["avg_rating"].round(2)
    display = display.rename(
        columns={
            "title": "Title",
            "genres": "Genres",
            "avg_rating": "Avg Rating",
            "num_ratings": "# Ratings",
        }
    )
    st.dataframe(
        display[["Title", "Genres", "Avg Rating", "# Ratings", score_label]],
        hide_index=True,
        use_container_width=True,
    )


st.title("🎬 Query-Based Movie Recommender")
st.caption("MovieLens (ml-latest-small) · TF-IDF content search + SVD collaborative filtering")

data, content_rec, collab_rec = get_engines()

with st.sidebar:
    st.header("About this dataset")
    st.metric("Movies", f"{len(data.movies):,}")
    st.metric("Ratings", f"{len(data.ratings):,}")
    st.metric("Users", f"{data.ratings['userId'].nunique():,}")
    st.divider()
    st.caption(
        "Two modes: search by free text (content-based), or get personalized "
        "picks for a known user ID (collaborative filtering)."
    )

tab_search, tab_user, tab_explore = st.tabs(
    ["🔎 Search / Query", "👤 Recommend for a User", "📊 Explore Dataset"]
)

with tab_search:
    st.subheader("Find movies by title, keyword, or theme")
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input(
            "Search query",
            placeholder="e.g. 'Toy Story', 'space adventure', 'heist thriller'",
        )
    with col2:
        top_n = st.number_input("Results", min_value=1, max_value=50, value=10)

    genre_filter = st.multiselect("Filter by genre (optional)", ALL_GENRES)

    if query:
        exact_matches = content_rec.find_title_matches(query, limit=5)

        if exact_matches:
            st.write(f"Closest title match: **{exact_matches[0]}** — showing similar movies:")
            results = content_rec.recommend_similar_to_title(exact_matches[0], top_n=top_n)
            if genre_filter:
                results = results[
                    results["genres_list"].apply(
                        lambda gl: any(g in gl for g in genre_filter)
                    )
                ]
            render_results(results, "similarity", "Similarity")

            with st.expander("Other close title matches"):
                st.write(", ".join(exact_matches))
        else:
            st.write("No title matched closely — treating this as a keyword/theme query:")
            results = content_rec.recommend_by_keywords(query, genres=genre_filter or None, top_n=top_n)
            render_results(results, "similarity", "Similarity")
    else:
        st.info("Type a movie title, a genre, or a theme (e.g. 'zombie comedy') to get started.")

with tab_user:
    st.subheader("Personalized recommendations")
    known_users = collab_rec.known_user_ids()
    user_id = st.selectbox(
        "Choose a user ID (from the dataset's 610 users)",
        options=known_users,
        index=0,
    )
    top_n_user = st.slider("Number of recommendations", min_value=5, max_value=30, value=10)

    if st.button("Get recommendations", type="primary"):
        recs = collab_rec.recommend_for_user(user_id, top_n=top_n_user)
        render_results(recs, "predicted_score", "Predicted Score")

        with st.expander(f"What user {user_id} has already rated highly"):
            watched = data.ratings[data.ratings["userId"] == user_id]
            watched = watched.merge(data.movies[["movieId", "title", "genres"]], on="movieId")
            watched = watched.sort_values("rating", ascending=False).head(10)
            st.dataframe(
                watched[["title", "genres", "rating"]].rename(
                    columns={"title": "Title", "genres": "Genres", "rating": "Rating"}
                ),
                hide_index=True,
                use_container_width=True,
            )

with tab_explore:
    st.subheader("Dataset overview")
    col1, col2 = st.columns(2)

    with col1:
        st.write("**Genre distribution**")
        genre_counts = data.movies["genres_list"].explode().value_counts()
        st.bar_chart(genre_counts)

    with col2:
        st.write("**Ratings distribution**")
        rating_counts = data.ratings["rating"].value_counts().sort_index()
        st.bar_chart(rating_counts)

    st.write("**Top rated movies (min. 50 ratings)**")
    popular = data.movies[data.movies["num_ratings"] >= 50].sort_values(
        "avg_rating", ascending=False
    ).head(15)
    st.dataframe(
        popular[["title", "genres", "avg_rating", "num_ratings"]].rename(
            columns={
                "title": "Title",
                "genres": "Genres",
                "avg_rating": "Avg Rating",
                "num_ratings": "# Ratings",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
