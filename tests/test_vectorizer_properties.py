"""
Property-based tests for vectorization module.

This module contains property-based tests using Hypothesis to validate
universal correctness properties of the vectorization pipeline.
"""

import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from src.vectorizer import create_vectorizer, fit_transform_tags


# Feature: movie-recommendation-system, Property 6: Vector dimensionality consistency
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=2, max_value=50),
    tag_length=st.integers(min_value=1, max_value=20),
    vocab_size=st.integers(min_value=1, max_value=10)
)
def test_property_vector_dimensionality_consistency(num_movies, tag_length, vocab_size):
    """
    Property 6: Vector Dimensionality Consistency
    
    **Validates: Requirements 4.2**
    
    For any set of movie tags vectorized together, all resulting vectors 
    should have identical dimensionality.
    
    This test verifies that:
    1. All vectors produced have the same number of dimensions
    2. Dimensionality is consistent regardless of input tag length
    3. Dimensionality is consistent regardless of number of movies
    4. The vectorizer produces a consistent feature space
    """
    # Generate random vocabulary
    vocab = [f'word{i}' for i in range(vocab_size)]
    
    # Generate random tags for each movie using the vocabulary
    tags_list = []
    for i in range(num_movies):
        # Each movie gets a random selection of words from the vocabulary
        num_words = min(tag_length, vocab_size)
        # Use a deterministic selection based on movie index to ensure variety
        selected_words = [vocab[j % vocab_size] for j in range(i, i + num_words)]
        tags_list.append(' '.join(selected_words))
    
    # Create Series of tags
    tags = pd.Series(tags_list)
    
    # Create vectorizer and transform tags
    vectorizer = create_vectorizer(max_features=5000)
    vectors = fit_transform_tags(tags, vectorizer)
    
    # Property verification: All vectors should have identical dimensionality
    n_movies, n_features = vectors.shape
    
    # Verify the number of movies matches input
    assert n_movies == num_movies, (
        f"Number of vectors ({n_movies}) should equal number of movies ({num_movies})"
    )
    
    # Verify all vectors have the same dimensionality
    for i in range(n_movies):
        vector_i = vectors[i]
        assert vector_i.shape[1] == n_features, (
            f"Vector {i} has dimensionality {vector_i.shape[1]}, expected {n_features}"
        )
    
    # Property verification: Dimensionality should be consistent
    # Convert to dense array to verify each row
    dense_vectors = vectors.toarray()
    for i in range(n_movies):
        assert len(dense_vectors[i]) == n_features, (
            f"Dense vector {i} has length {len(dense_vectors[i])}, expected {n_features}"
        )
    
    # Property verification: All rows should have the same shape
    for i in range(n_movies):
        assert dense_vectors[i].shape == (n_features,), (
            f"Vector {i} has shape {dense_vectors[i].shape}, expected ({n_features},)"
        )


# Feature: movie-recommendation-system, Property 7: Movie-vector mapping preservation
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=2, max_value=50),
    vocab_size=st.integers(min_value=1, max_value=20)
)
def test_property_movie_vector_mapping_preservation(num_movies, vocab_size):
    """
    Property 7: Movie-Vector Mapping Preservation
    
    **Validates: Requirements 4.3**
    
    For any movie in the dataset, retrieving its vector using its identifier 
    should return the vector corresponding to that movie's tags.
    
    This test verifies that:
    1. Each movie's index maps to the correct vector
    2. The mapping is preserved throughout the vectorization process
    3. Retrieving a vector by index returns the vector for that specific movie
    4. The order of movies is maintained in the vector matrix
    """
    # Generate random vocabulary
    vocab = [f'word{i}' for i in range(vocab_size)]
    
    # Generate unique tags for each movie
    tags_list = []
    for i in range(num_movies):
        # Each movie gets a unique combination of words
        # Use modulo to cycle through vocab and create variety
        num_words = min(3, vocab_size)
        selected_words = [vocab[(i + j) % vocab_size] for j in range(num_words)]
        tags_list.append(' '.join(selected_words))
    
    # Create Series of tags with explicit index
    tags = pd.Series(tags_list, index=range(num_movies))
    
    # Create vectorizer and transform tags
    vectorizer = create_vectorizer(max_features=5000)
    vectors = fit_transform_tags(tags, vectorizer)
    
    # Property verification: For each movie, verify its vector can be retrieved by index
    for movie_idx in range(num_movies):
        # Retrieve the vector for this movie
        movie_vector = vectors[movie_idx]
        
        # Verify the vector corresponds to the correct movie
        # The vector should be at the same position as the movie in the input
        assert movie_vector.shape[0] == 1, (
            f"Movie {movie_idx} vector should be a single row, got shape {movie_vector.shape}"
        )
        
        # Verify we can retrieve the vector and it's not None
        assert movie_vector is not None, (
            f"Movie {movie_idx} vector should not be None"
        )
        
        # Verify the vector is at the correct index position
        # by checking that the row index matches
        retrieved_vector = vectors[movie_idx]
        assert (retrieved_vector != movie_vector).nnz == 0, (
            f"Retrieved vector for movie {movie_idx} does not match original"
        )
    
    # Property verification: Verify mapping preservation by re-vectorizing individual tags
    # and comparing with the batch vectorization
    for movie_idx in range(num_movies):
        # Get the original tag for this movie
        original_tag = tags.iloc[movie_idx]
        
        # Transform just this tag using the already-fitted vectorizer
        single_vector = vectorizer.transform([original_tag])
        
        # Get the vector from the batch transformation
        batch_vector = vectors[movie_idx]
        
        # Verify they are identical
        assert (single_vector != batch_vector).nnz == 0, (
            f"Movie {movie_idx}: Single transformation differs from batch transformation. "
            f"Tag: '{original_tag}'"
        )
    
    # Property verification: Verify the number of vectors matches the number of movies
    assert vectors.shape[0] == num_movies, (
        f"Number of vectors ({vectors.shape[0]}) should equal number of movies ({num_movies})"
    )
    
    # Property verification: Verify each movie has a unique position in the vector matrix
    # by checking that we can access all indices from 0 to num_movies-1
    for movie_idx in range(num_movies):
        try:
            _ = vectors[movie_idx]
        except IndexError:
            pytest.fail(f"Cannot access vector at index {movie_idx}, mapping is broken")
