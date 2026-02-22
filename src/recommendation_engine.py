"""
Recommendation engine module for movie recommendation system.

This module provides functions to compute similarity between movies
and generate recommendations based on cosine similarity.
"""

import logging
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import numpy as np
from numpy import ndarray

logger = logging.getLogger(__name__)


def compute_similarity_matrix(vectors: csr_matrix) -> ndarray:
    """
    Compute cosine similarity matrix for all movie pairs.
    
    Args:
        vectors: Sparse matrix of movie vectors (n_movies, n_features)
    
    Returns:
        2D array of shape (n_movies, n_movies) with similarity scores
        Each element [i, j] represents the cosine similarity between movie i and movie j
    """
    try:
        logger.info(f"Computing similarity matrix for {vectors.shape[0]} movies")
        similarity_matrix = cosine_similarity(vectors, vectors)
        logger.info(f"Similarity matrix computed. Shape: {similarity_matrix.shape}")
        return similarity_matrix
    except Exception as e:
        logger.error(f"Error computing similarity matrix: {str(e)}")
        raise


def get_movie_index(title: str, df) -> int:
    """
    Get index of movie by title.

    Args:
        title: Movie title to search for
        df: DataFrame containing movies with 'title' column

    Returns:
        Index of movie in DataFrame

    Raises:
        ValueError: If movie title not found in dataset
    """
    matches = df[df['title'] == title]
    if matches.empty:
        # Provide helpful error message with sample titles
        available = df['title'].head(5).tolist()
        error_msg = f"Movie '{title}' not found. Available movies include: {', '.join(available)}"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    movie_idx = matches.index[0]
    logger.debug(f"Found movie '{title}' at index {movie_idx}")
    return movie_idx


def recommend_movies(
    movie_title: str,
    similarity_matrix: ndarray,
    df,
    n: int = 5
) -> list:
    """
    Generate top N movie recommendations based on similarity.

    Args:
        movie_title: Title of selected movie
        similarity_matrix: Precomputed similarity matrix (n_movies, n_movies)
        df: DataFrame containing movie data with 'title' column
        n: Number of recommendations to return (default: 5)

    Returns:
        List of dictionaries containing recommended movie information.
        Each dict contains: 'title', 'movie_id', 'similarity_score'

    Raises:
        ValueError: If movie_title not found in dataset
    """
    try:
        logger.info(f"Generating {n} recommendations for movie: '{movie_title}'")
        
        # Get index of selected movie
        movie_idx = get_movie_index(movie_title, df)

        # Get similarity scores for this movie
        similarity_scores = similarity_matrix[movie_idx]

        # Create list of (index, score) tuples
        movie_scores = list(enumerate(similarity_scores))

        # Sort by similarity score in descending order
        movie_scores.sort(key=lambda x: x[1], reverse=True)

        # Exclude the selected movie itself (it will be first with score 1.0)
        # and get top N recommendations
        recommendations = []
        for idx, score in movie_scores[1:n+1]:  # Skip first (self) and get next N
            recommendations.append({
                'title': df.iloc[idx]['title'],
                'movie_id': df.iloc[idx]['movie_id'],
                'similarity_score': float(score)
            })

        logger.info(f"Successfully generated {len(recommendations)} recommendations for '{movie_title}'")
        return recommendations
        
    except ValueError as e:
        logger.error(f"ValueError in recommend_movies: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in recommend_movies: {str(e)}")
        raise
