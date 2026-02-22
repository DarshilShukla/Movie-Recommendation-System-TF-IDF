"""
Unit tests for vectorization module.
"""

import pytest
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from src.vectorizer import create_vectorizer, fit_transform_tags


def test_create_vectorizer_default_config():
    """Test vectorizer creation with default configuration."""
    vectorizer = create_vectorizer()
    
    assert isinstance(vectorizer, CountVectorizer)
    assert vectorizer.max_features == 5000
    assert vectorizer.stop_words == 'english'


def test_create_vectorizer_custom_max_features():
    """Test vectorizer creation with custom max_features."""
    vectorizer = create_vectorizer(max_features=1000)
    
    assert vectorizer.max_features == 1000
    assert vectorizer.stop_words == 'english'


def test_fit_transform_tags_with_sample_data():
    """Test vectorization with sample tags."""
    tags = pd.Series([
        'action adventure scifi',
        'comedy romance drama',
        'action thriller crime'
    ])
    
    vectorizer = create_vectorizer()
    vectors = fit_transform_tags(tags, vectorizer)
    
    # Check output shape
    assert vectors.shape[0] == 3  # 3 movies
    assert vectors.shape[1] > 0  # At least some features
    
    # Check it's a sparse matrix
    assert hasattr(vectors, 'toarray')


def test_fit_transform_tags_consistent_dimensions():
    """Test that all vectors have consistent dimensions."""
    tags = pd.Series([
        'action adventure scifi samworthington',
        'comedy romance',
        'action thriller crime mystery suspense'
    ])
    
    vectorizer = create_vectorizer()
    vectors = fit_transform_tags(tags, vectorizer)
    
    # All rows should have same number of columns
    assert vectors.shape[0] == 3
    n_features = vectors.shape[1]
    
    # Verify each row has the same dimensionality
    for i in range(vectors.shape[0]):
        assert vectors[i].shape[1] == n_features


def test_fit_transform_tags_removes_stop_words():
    """Test that stop words are removed during vectorization."""
    tags = pd.Series([
        'the quick brown fox',
        'a lazy dog sleeps'
    ])
    
    vectorizer = create_vectorizer()
    vectors = fit_transform_tags(tags, vectorizer)
    
    # Get feature names
    feature_names = vectorizer.get_feature_names_out()
    
    # Common stop words should not be in features
    stop_words = ['the', 'a', 'an', 'and', 'or', 'but']
    for word in stop_words:
        assert word not in feature_names


def test_fit_transform_tags_with_empty_strings():
    """Test handling of empty strings in tags (edge case)."""
    tags = pd.Series([
        'action adventure',
        '',
        'comedy drama'
    ])
    
    vectorizer = create_vectorizer()
    vectors = fit_transform_tags(tags, vectorizer)
    
    # Should still produce vectors for all entries
    assert vectors.shape[0] == 3
    
    # Empty string should produce zero vector
    empty_vector = vectors[1].toarray()[0]
    assert sum(empty_vector) == 0


def test_vectorization_with_movie_like_tags():
    """Test vectorization with realistic movie tags including cast and genres."""
    tags = pd.Series([
        'action adventure scifi samworthington zoesaldana jamescameron avatar alien',
        'comedy drama romance tomhanks merrylstreep stevenspielberg love family',
        'thriller crime mystery bradpitt morganfreeman davefincher detective murder'
    ])
    
    vectorizer = create_vectorizer()
    vectors = fit_transform_tags(tags, vectorizer)
    
    # Verify output shape
    assert vectors.shape[0] == 3  # 3 movies
    assert vectors.shape[1] > 0  # Has features
    
    # Verify vectors are different (movies have different content)
    dense_vectors = vectors.toarray()
    assert not (dense_vectors[0] == dense_vectors[1]).all()
    assert not (dense_vectors[1] == dense_vectors[2]).all()
    assert not (dense_vectors[0] == dense_vectors[2]).all()


def test_vectorizer_respects_max_features():
    """Test that vectorizer respects max_features parameter."""
    # Create tags with many unique words
    words = [f'word{i}' for i in range(100)]
    tags = pd.Series([' '.join(words)])
    
    # Create vectorizer with small max_features
    vectorizer = create_vectorizer(max_features=10)
    vectors = fit_transform_tags(tags, vectorizer)
    
    # Number of features should not exceed max_features
    assert vectors.shape[1] <= 10
    
    # Verify the vectorizer has the correct configuration
    assert vectorizer.max_features == 10


def test_vectorization_with_single_movie():
    """Test vectorization with a single movie (edge case)."""
    tags = pd.Series(['action adventure scifi'])
    
    vectorizer = create_vectorizer()
    vectors = fit_transform_tags(tags, vectorizer)
    
    # Should produce a single vector
    assert vectors.shape[0] == 1
    assert vectors.shape[1] > 0
    
    # Vector should not be empty
    assert vectors.nnz > 0  # At least some non-zero elements


def test_consistent_dimensions_across_different_tag_lengths():
    """Test that vectors have consistent dimensions regardless of tag length."""
    tags = pd.Series([
        'action',  # Short tag
        'action adventure scifi thriller mystery suspense drama',  # Long tag
        'comedy romance',  # Medium tag
        ''  # Empty tag
    ])
    
    vectorizer = create_vectorizer()
    vectors = fit_transform_tags(tags, vectorizer)
    
    # All vectors should have the same dimensionality
    n_features = vectors.shape[1]
    for i in range(vectors.shape[0]):
        assert vectors[i].shape[1] == n_features
