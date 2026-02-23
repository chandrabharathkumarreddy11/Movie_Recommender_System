import streamlit as st
import pandas as pd
from recommender import recommend   # ✅ lowercase file name

# Page config
st.set_page_config(
    page_title="Movie Recommender System",
    page_icon="🎬",
    layout="centered"
)

# Title
st.title("🎬 Movie Recommendation System")
st.write("Get movie recommendations based on content similarity")

# ✅ FIX: use RAW STRING for Windows path
movies = pd.read_csv(
    r"C:\Users\mcbkr\Downloads\tmdb_5000_movies.csv\tmdb_5000_movies.csv"
)

# Movie selection dropdown
selected_movie = st.selectbox(
    "Select a movie",
    movies['title'].values
)

# Recommend button
if st.button("Recommend"):
    with st.spinner("Finding similar movies... 🍿"):
        recommendations = recommend(selected_movie)

    st.subheader("Recommended Movies")
    for movie in recommendations:
        st.write("👉", movie)
