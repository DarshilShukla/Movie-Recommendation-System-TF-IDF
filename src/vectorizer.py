"""
Vectorization module for movie recommendation system.

This module provides functions to convert text tags into numerical vectors
using scikit-learn's CountVectorizer or TfidfVectorizer.
"""

import logging
from sklearn.feature_extraction.text import CountVectorizer
from pandas import Series
from scipy.sparse import csr_matrix

logger = logging.getLogger(__name__)


def create_vectorizer(max_features: int = 5000) -> CountVectorizer:
    """
    Create and configure text vectorizer.
    
    Args:
        max_features: Maximum number of features to extract (default: 5000)
    
    Returns:
        Configured CountVectorizer instance
    """
    logger.info(f"Creating vectorizer with max_features={max_features}")
    return CountVectorizer(
        max_features=max_features,
        stop_words='english'
    )


def fit_transform_tags(tags: Series, vectorizer: CountVectorizer) -> csr_matrix:
    """
    Fit vectorizer on tags and transform to vector representation.
    
    Args:
        tags: Series containing tag strings
        vectorizer: Vectorizer instance
    
    Returns:
        Sparse matrix of shape (n_movies, n_features)
    """
    try:
        logger.info(f"Vectorizing {len(tags)} movie tags")
        vectors = vectorizer.fit_transform(tags)
        logger.info(f"Vectorization complete. Shape: {vectors.shape}")
        return vectors
    except Exception as e:
        logger.error(f"Error during vectorization: {str(e)}")
        raise
