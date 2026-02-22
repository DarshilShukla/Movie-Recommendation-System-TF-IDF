"""
Movie Recommendation System - Streamlit Web Application

This application provides a web interface for the content-based movie
recommendation system. Users can select a movie and receive recommendations
for similar movies based on metadata similarity.
"""

import streamlit as st
import pandas as pd
import logging
from typing import Tuple
from numpy import ndarray

from src.data_processor import load_datasets, extract_metadata, build_tags_column
from src.vectorizer import create_vectorizer, fit_transform_tags
from src.recommendation_engine import compute_similarity_matrix, recommend_movies
from src.poster_service import get_tmdb_poster_url, get_placeholder_image
from src.logging_config import setup_logging

# Configure logging
setup_logging()
logger = logging.getLogger(__name__)


@st.cache_data
def initialize_app() -> Tuple[pd.DataFrame, ndarray]:
    """
    Initialize application by loading data and computing similarity.
    
    This function loads the TMDB datasets, processes metadata, creates tags,
    vectorizes the text, and computes the similarity matrix. Results are cached
    to avoid recomputation on every interaction.
    
    Returns:
        Tuple of (movies_dataframe, similarity_matrix)
    
    Raises:
        FileNotFoundError: If dataset files are not found
        ValueError: If data processing fails
    """
    try:
        logger.info("Initializing application - loading datasets")
        
        # Load and merge datasets
        df = load_datasets('data/tmdb_5000_movies.csv', 'data/tmdb_5000_credits.csv')
        
        # Extract metadata
        logger.info("Extracting metadata")
        df = extract_metadata(df)
        
        # Build tags column
        logger.info("Building tags column")
        df = build_tags_column(df)
        
        # Vectorize tags
        logger.info("Vectorizing tags")
        vectorizer = create_vectorizer(max_features=5000)
        vectors = fit_transform_tags(df['tags'], vectorizer)
        
        # Compute similarity matrix
        logger.info("Computing similarity matrix")
        similarity_matrix = compute_similarity_matrix(vectors)
        
        logger.info(f"Initialization complete. Loaded {len(df)} movies")
        
        return df, similarity_matrix
        
    except FileNotFoundError as e:
        logger.error(f"Dataset files not found: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Error during initialization: {str(e)}")
        raise


def main():
    """Main application entry point."""
    
    # Set page configuration
    st.set_page_config(
        page_title="Movie Recommendation System",
        page_icon="🎬",
        layout="wide"
    )
    
    # Application title and description
    st.title("🎬 Movie Recommendation System")
    st.markdown("""
    Welcome to the Movie Recommendation System! Select a movie below to discover 
    similar movies based on content analysis including genres, cast, crew, and plot.
    """)
    
    # Initialize application
    try:
        with st.spinner("Loading movie database..."):
            df, similarity_matrix = initialize_app()
    except FileNotFoundError:
        st.error("""
        **Error: Dataset files not found**
        
        Please ensure the following files exist in the `data/` directory:
        - `tmdb_5000_movies.csv`
        - `tmdb_5000_credits.csv`
        
        You can download these files from the TMDB 5000 Movie Dataset on Kaggle.
        """)
        st.stop()
    except Exception as e:
        st.error(f"""
        **Error loading data**
        
        An unexpected error occurred while loading the movie database: {str(e)}
        
        Please check the logs for more details.
        """)
        logger.exception("Failed to initialize application")
        st.stop()
    
    # Movie selection UI
    st.subheader("Select a Movie")
    
    movie_titles = sorted(df['title'].tolist())
    selected_movie = st.selectbox(
        "Choose a movie to get recommendations:",
        options=movie_titles,
        index=0
    )
    
    # Get recommendations button
    if st.button("Get Recommendations", type="primary"):
        try:
            with st.spinner("Finding similar movies..."):
                recommendations = recommend_movies(
                    selected_movie,
                    similarity_matrix,
                    df,
                    n=5
                )
            
            # Display recommendations
            st.subheader(f"Movies Similar to '{selected_movie}'")
            
            # Create grid layout with 5 columns
            cols = st.columns(5)
            
            for idx, rec in enumerate(recommendations):
                with cols[idx]:
                    # Display movie title
                    st.markdown(f"**{rec['title']}**")
                    
                    # Display similarity score
                    similarity_pct = rec['similarity_score'] * 100
                    st.caption(f"Similarity: {similarity_pct:.1f}%")
                    
                    # Fetch and display poster
                    try:
                        poster_url = get_tmdb_poster_url(rec['movie_id'])
                        if poster_url:
                            st.image(poster_url, use_container_width=True)
                        else:
                            placeholder_url = get_placeholder_image()
                            st.image(placeholder_url, use_container_width=True)
                    except Exception as e:
                        logger.warning(f"Failed to fetch poster for {rec['title']}: {str(e)}")
                        placeholder_url = get_placeholder_image()
                        st.image(placeholder_url, use_container_width=True)
        
        except ValueError as e:
            st.error(f"**Error:** {str(e)}")
            logger.error(f"Recommendation error: {str(e)}")
        except Exception as e:
            st.error("""
            **An unexpected error occurred**
            
            We encountered an issue while generating recommendations. 
            Please try again or select a different movie.
            """)
            logger.exception("Unexpected error during recommendation generation")


if __name__ == "__main__":
    main()
