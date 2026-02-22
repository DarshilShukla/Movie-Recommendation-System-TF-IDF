"""
Property-based tests for recommendation engine module.

This module contains property-based tests using Hypothesis to validate
universal correctness properties of the recommendation engine.
"""

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from scipy.sparse import csr_matrix
from src.recommendation_engine import compute_similarity_matrix


# Feature: movie-recommendation-system, Property 8: Cosine similarity range validity
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=2, max_value=50),
    num_features=st.integers(min_value=1, max_value=100),
    seed=st.integers(min_value=0, max_value=10000)
)
def test_property_cosine_similarity_range_validity(num_movies, num_features, seed):
    """
    Property 8: Cosine Similarity Range Validity
    
    **Validates: Requirements 5.1**
    
    For any two movie vectors, the computed cosine similarity score should be 
    in the valid range [-1, 1], with most content-based similarities being non-negative.
    
    This test verifies that:
    1. All similarity scores are within the mathematical range [-1, 1]
    2. The similarity matrix contains no invalid values (NaN, inf)
    3. For content-based vectors (non-negative features), similarities are typically >= 0
    4. The property holds for various vector dimensions and dataset sizes
    """
    # Set random seed for reproducibility within this test
    np.random.seed(seed)
    
    # Generate random non-negative vectors (typical for content-based features)
    # Using non-negative values simulates TF-IDF or Bag-of-Words vectors
    vectors_dense = np.random.rand(num_movies, num_features)
    
    # Convert to sparse matrix (as used in the actual system)
    vectors = csr_matrix(vectors_dense)
    
    # Compute similarity matrix
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Property verification 1: All scores should be in valid range [-1, 1]
    # Allow small tolerance for floating-point precision errors
    tolerance = 1e-7
    assert np.all(similarity_matrix >= -1.0 - tolerance), (
        f"Found similarity scores below -1.0: min={np.min(similarity_matrix)}"
    )
    assert np.all(similarity_matrix <= 1.0 + tolerance), (
        f"Found similarity scores above 1.0: max={np.max(similarity_matrix)}"
    )
    
    # Property verification 2: No invalid values (NaN or inf)
    assert not np.any(np.isnan(similarity_matrix)), (
        "Similarity matrix contains NaN values"
    )
    assert not np.any(np.isinf(similarity_matrix)), (
        "Similarity matrix contains infinite values"
    )
    
    # Property verification 3: For non-negative vectors, similarities should be non-negative
    # (This is a mathematical property of cosine similarity with non-negative vectors)
    assert np.all(similarity_matrix >= 0.0), (
        f"Found negative similarity scores for non-negative vectors: "
        f"min={np.min(similarity_matrix)}"
    )
    
    # Property verification 4: Diagonal elements should be 1.0 (self-similarity)
    # This is a special case of the range property
    for i in range(num_movies):
        assert np.isclose(similarity_matrix[i, i], 1.0, atol=1e-7), (
            f"Self-similarity for movie {i} is {similarity_matrix[i, i]}, expected 1.0"
        )
    
    # Property verification 5: Matrix should be symmetric
    # (cosine similarity is symmetric: sim(a,b) = sim(b,a))
    assert np.allclose(similarity_matrix, similarity_matrix.T, atol=1e-7), (
        "Similarity matrix is not symmetric"
    )


# Additional property test with mixed positive/negative vectors
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=2, max_value=30),
    num_features=st.integers(min_value=1, max_value=50),
    seed=st.integers(min_value=0, max_value=10000)
)
def test_property_cosine_similarity_range_with_negative_values(num_movies, num_features, seed):
    """
    Property 8 (Extended): Cosine Similarity Range Validity with Negative Values
    
    **Validates: Requirements 5.1**
    
    For any two movie vectors (including those with negative values), 
    the computed cosine similarity score should be in the valid range [-1, 1].
    
    This test extends Property 8 to handle edge cases with negative feature values,
    which might occur in certain vectorization schemes or normalized data.
    """
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Generate random vectors with both positive and negative values
    # This tests the full range of cosine similarity
    vectors_dense = np.random.randn(num_movies, num_features)
    
    # Convert to sparse matrix
    vectors = csr_matrix(vectors_dense)
    
    # Compute similarity matrix
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Property verification: All scores should be in valid range [-1, 1]
    # Allow small tolerance for floating-point precision errors
    tolerance = 1e-7
    assert np.all(similarity_matrix >= -1.0 - tolerance), (
        f"Found similarity scores below -1.0: min={np.min(similarity_matrix)}"
    )
    assert np.all(similarity_matrix <= 1.0 + tolerance), (
        f"Found similarity scores above 1.0: max={np.max(similarity_matrix)}"
    )
    
    # Property verification: No invalid values
    assert not np.any(np.isnan(similarity_matrix)), (
        "Similarity matrix contains NaN values"
    )
    assert not np.any(np.isinf(similarity_matrix)), (
        "Similarity matrix contains infinite values"
    )
    
    # Property verification: Diagonal should still be 1.0
    for i in range(num_movies):
        assert np.isclose(similarity_matrix[i, i], 1.0, atol=1e-7), (
            f"Self-similarity for movie {i} is {similarity_matrix[i, i]}, expected 1.0"
        )


# Edge case: Zero vectors
@settings(max_examples=50)
@given(
    num_movies=st.integers(min_value=2, max_value=20),
    num_features=st.integers(min_value=1, max_value=50),
    num_zero_vectors=st.integers(min_value=1, max_value=5)
)
def test_property_cosine_similarity_with_zero_vectors(num_movies, num_features, num_zero_vectors):
    """
    Property 8 (Edge Case): Cosine Similarity Range with Zero Vectors
    
    **Validates: Requirements 5.1**
    
    For datasets containing zero vectors (movies with no features), 
    the similarity scores should still be in the valid range and handle 
    the edge case gracefully.
    """
    # Ensure we don't have more zero vectors than total movies
    num_zero_vectors = min(num_zero_vectors, num_movies - 1)
    
    # Generate random non-negative vectors
    vectors_dense = np.random.rand(num_movies, num_features)
    
    # Set some vectors to zero
    for i in range(num_zero_vectors):
        vectors_dense[i] = 0.0
    
    # Convert to sparse matrix
    vectors = csr_matrix(vectors_dense)
    
    # Compute similarity matrix
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Property verification: All scores should be in valid range [-1, 1]
    # Note: cosine_similarity handles zero vectors by returning 0.0
    # Allow small tolerance for floating-point precision errors
    tolerance = 1e-7
    assert np.all(similarity_matrix >= -1.0 - tolerance), (
        f"Found similarity scores below -1.0: min={np.min(similarity_matrix)}"
    )
    assert np.all(similarity_matrix <= 1.0 + tolerance), (
        f"Found similarity scores above 1.0: max={np.max(similarity_matrix)}"
    )
    
    # Property verification: No NaN or inf values
    assert not np.any(np.isnan(similarity_matrix)), (
        "Similarity matrix contains NaN values"
    )
    assert not np.any(np.isinf(similarity_matrix)), (
        "Similarity matrix contains infinite values"
    )
    
    # Property verification: Zero vectors should have 0.0 similarity with non-zero vectors
    for i in range(num_zero_vectors):
        for j in range(num_zero_vectors, num_movies):
            assert similarity_matrix[i, j] == 0.0, (
                f"Zero vector {i} should have 0.0 similarity with non-zero vector {j}, "
                f"got {similarity_matrix[i, j]}"
            )


# Feature: movie-recommendation-system, Property 9: Similarity matrix completeness
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=2, max_value=50),
    num_features=st.integers(min_value=1, max_value=100),
    seed=st.integers(min_value=0, max_value=10000)
)
def test_property_similarity_matrix_completeness(num_movies, num_features, seed):
    """
    Property 9: Similarity Matrix Completeness
    
    **Validates: Requirements 5.2**
    
    For any movie in the dataset, the similarity matrix should contain 
    similarity scores comparing it to all other movies in the dataset.
    
    This test verifies that:
    1. The similarity matrix has the correct shape (n_movies x n_movies)
    2. Every movie has a similarity score with every other movie
    3. No entries are missing or undefined
    4. The matrix is complete for all possible movie pairs
    """
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Generate random non-negative vectors (typical for content-based features)
    vectors_dense = np.random.rand(num_movies, num_features)
    
    # Convert to sparse matrix (as used in the actual system)
    vectors = csr_matrix(vectors_dense)
    
    # Compute similarity matrix
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Property verification 1: Matrix should have correct shape
    expected_shape = (num_movies, num_movies)
    assert similarity_matrix.shape == expected_shape, (
        f"Similarity matrix has shape {similarity_matrix.shape}, "
        f"expected {expected_shape}"
    )
    
    # Property verification 2: Every movie should have similarity scores with all other movies
    # This means every row and column should be fully populated
    for movie_idx in range(num_movies):
        # Check row completeness: movie_idx compared to all other movies
        row = similarity_matrix[movie_idx, :]
        assert len(row) == num_movies, (
            f"Movie {movie_idx} row has {len(row)} entries, expected {num_movies}"
        )
        
        # Check column completeness: all other movies compared to movie_idx
        col = similarity_matrix[:, movie_idx]
        assert len(col) == num_movies, (
            f"Movie {movie_idx} column has {len(col)} entries, expected {num_movies}"
        )
    
    # Property verification 3: No entries should be missing (NaN) or undefined
    assert not np.any(np.isnan(similarity_matrix)), (
        "Similarity matrix contains NaN values - matrix is incomplete"
    )
    
    # Property verification 4: All entries should be defined (not inf)
    assert not np.any(np.isinf(similarity_matrix)), (
        "Similarity matrix contains infinite values - matrix is incomplete"
    )
    
    # Property verification 5: For any specific movie, verify it has scores for all others
    # Pick a random movie and verify completeness
    if num_movies > 1:
        test_movie_idx = seed % num_movies
        similarities_for_test_movie = similarity_matrix[test_movie_idx, :]
        
        # Should have exactly num_movies similarity scores
        assert similarities_for_test_movie.shape[0] == num_movies, (
            f"Movie {test_movie_idx} has {similarities_for_test_movie.shape[0]} "
            f"similarity scores, expected {num_movies}"
        )
        
        # All scores should be valid numbers
        assert np.all(np.isfinite(similarities_for_test_movie)), (
            f"Movie {test_movie_idx} has invalid similarity scores"
        )


# Edge case: Single movie dataset
def test_property_similarity_matrix_completeness_single_movie():
    """
    Property 9 (Edge Case): Similarity Matrix Completeness for Single Movie
    
    **Validates: Requirements 5.2**
    
    For a dataset with a single movie, the similarity matrix should still be 
    complete with a 1x1 matrix containing the self-similarity score of 1.0.
    """
    # Create a single movie vector
    num_movies = 1
    num_features = 10
    vectors_dense = np.random.rand(num_movies, num_features)
    vectors = csr_matrix(vectors_dense)
    
    # Compute similarity matrix
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Property verification: Matrix should be 1x1
    assert similarity_matrix.shape == (1, 1), (
        f"Single movie similarity matrix has shape {similarity_matrix.shape}, expected (1, 1)"
    )
    
    # Property verification: Single entry should be 1.0 (self-similarity)
    assert np.isclose(similarity_matrix[0, 0], 1.0, atol=1e-7), (
        f"Single movie self-similarity is {similarity_matrix[0, 0]}, expected 1.0"
    )


# Edge case: Large dataset
@settings(max_examples=20)
@given(
    num_movies=st.integers(min_value=100, max_value=500),
    num_features=st.integers(min_value=50, max_value=200),
    seed=st.integers(min_value=0, max_value=10000)
)
def test_property_similarity_matrix_completeness_large_dataset(num_movies, num_features, seed):
    """
    Property 9 (Scalability): Similarity Matrix Completeness for Large Datasets
    
    **Validates: Requirements 5.2**
    
    For larger datasets, the similarity matrix should still be complete,
    verifying that the property holds at scale.
    """
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Generate random vectors for a larger dataset
    vectors_dense = np.random.rand(num_movies, num_features)
    vectors = csr_matrix(vectors_dense)
    
    # Compute similarity matrix
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Property verification 1: Correct shape
    assert similarity_matrix.shape == (num_movies, num_movies), (
        f"Large dataset similarity matrix has shape {similarity_matrix.shape}, "
        f"expected ({num_movies}, {num_movies})"
    )
    
    # Property verification 2: No missing values
    assert not np.any(np.isnan(similarity_matrix)), (
        "Large dataset similarity matrix contains NaN values"
    )
    
    # Property verification 3: All values are finite
    assert np.all(np.isfinite(similarity_matrix)), (
        "Large dataset similarity matrix contains non-finite values"
    )
    
    # Property verification 4: Sample a few random movies and verify completeness
    sample_size = min(10, num_movies)
    np.random.seed(seed)
    sample_indices = np.random.choice(num_movies, size=sample_size, replace=False)
    
    for movie_idx in sample_indices:
        row = similarity_matrix[movie_idx, :]
        assert row.shape[0] == num_movies, (
            f"Movie {movie_idx} in large dataset has incomplete row"
        )
        assert np.all(np.isfinite(row)), (
            f"Movie {movie_idx} in large dataset has invalid similarity scores"
        )



# Property tests for recommendation functions

import pandas as pd
from src.recommendation_engine import get_movie_index, recommend_movies


# Feature: movie-recommendation-system, Property 10: Self-exclusion in recommendations
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=6, max_value=50),
    selected_movie_idx=st.integers(min_value=0, max_value=49),
    num_recommendations=st.integers(min_value=1, max_value=10),
    seed=st.integers(min_value=0, max_value=10000)
)
def test_property_self_exclusion_in_recommendations(num_movies, selected_movie_idx, num_recommendations, seed):
    """
    Property 10: Self-Exclusion in Recommendations
    
    **Validates: Requirements 6.2**
    
    For any movie selected for recommendations, the returned recommendation list 
    should not contain the selected movie itself.
    
    This test verifies that:
    1. The selected movie is never included in its own recommendations
    2. This property holds regardless of similarity scores
    3. This property holds for any movie in the dataset
    4. This property holds for any number of requested recommendations
    """
    # Ensure selected_movie_idx is within bounds
    selected_movie_idx = selected_movie_idx % num_movies
    
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Create sample DataFrame with movie titles and IDs
    df = pd.DataFrame({
        'title': [f'Movie_{i}' for i in range(num_movies)],
        'movie_id': list(range(1, num_movies + 1))
    })
    
    # Generate random similarity matrix
    # Use non-negative values for realistic content-based similarities
    similarity_matrix = np.random.rand(num_movies, num_movies)
    
    # Make matrix symmetric
    similarity_matrix = (similarity_matrix + similarity_matrix.T) / 2
    
    # Set diagonal to 1.0 (self-similarity)
    np.fill_diagonal(similarity_matrix, 1.0)
    
    # Get the selected movie title
    selected_movie_title = df.iloc[selected_movie_idx]['title']
    
    # Get recommendations
    recommendations = recommend_movies(
        selected_movie_title, 
        similarity_matrix, 
        df, 
        n=num_recommendations
    )
    
    # Property verification 1: Selected movie should not be in recommendations
    rec_titles = [rec['title'] for rec in recommendations]
    assert selected_movie_title not in rec_titles, (
        f"Selected movie '{selected_movie_title}' found in its own recommendations: {rec_titles}"
    )
    
    # Property verification 2: Selected movie ID should not be in recommendations
    selected_movie_id = df.iloc[selected_movie_idx]['movie_id']
    rec_ids = [rec['movie_id'] for rec in recommendations]
    assert selected_movie_id not in rec_ids, (
        f"Selected movie ID {selected_movie_id} found in its own recommendations: {rec_ids}"
    )
    
    # Property verification 3: All recommended movies should be different from selected movie
    for rec in recommendations:
        assert rec['title'] != selected_movie_title, (
            f"Recommendation contains selected movie: {rec['title']}"
        )
        assert rec['movie_id'] != selected_movie_id, (
            f"Recommendation contains selected movie ID: {rec['movie_id']}"
        )


# Feature: movie-recommendation-system, Property 11: Recommendation ranking order
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=6, max_value=50),
    selected_movie_idx=st.integers(min_value=0, max_value=49),
    num_recommendations=st.integers(min_value=2, max_value=10),
    seed=st.integers(min_value=0, max_value=10000)
)
def test_property_recommendation_ranking_order(num_movies, selected_movie_idx, num_recommendations, seed):
    """
    Property 11: Recommendation Ranking Order
    
    **Validates: Requirements 6.3**
    
    For any list of recommendations, the similarity scores should be in 
    descending order (highest similarity first).
    
    This test verifies that:
    1. Recommendations are sorted by similarity score in descending order
    2. Each recommendation has a lower or equal similarity score than the previous one
    3. The first recommendation has the highest similarity score
    4. This property holds for any movie and any number of recommendations
    """
    # Ensure selected_movie_idx is within bounds
    selected_movie_idx = selected_movie_idx % num_movies
    
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': [f'Movie_{i}' for i in range(num_movies)],
        'movie_id': list(range(1, num_movies + 1))
    })
    
    # Generate random similarity matrix
    similarity_matrix = np.random.rand(num_movies, num_movies)
    
    # Make matrix symmetric
    similarity_matrix = (similarity_matrix + similarity_matrix.T) / 2
    
    # Set diagonal to 1.0 (self-similarity)
    np.fill_diagonal(similarity_matrix, 1.0)
    
    # Get the selected movie title
    selected_movie_title = df.iloc[selected_movie_idx]['title']
    
    # Get recommendations
    recommendations = recommend_movies(
        selected_movie_title, 
        similarity_matrix, 
        df, 
        n=num_recommendations
    )
    
    # Property verification 1: Recommendations should not be empty
    assert len(recommendations) > 0, "Recommendations list is empty"
    
    # Property verification 2: Similarity scores should be in descending order
    scores = [rec['similarity_score'] for rec in recommendations]
    
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1], (
            f"Recommendations not in descending order: "
            f"score[{i}]={scores[i]} < score[{i+1}]={scores[i+1]}"
        )
    
    # Property verification 3: Scores should match sorted order
    sorted_scores = sorted(scores, reverse=True)
    assert scores == sorted_scores, (
        f"Recommendation scores {scores} do not match descending order {sorted_scores}"
    )
    
    # Property verification 4: First recommendation should have highest score
    if len(recommendations) > 1:
        first_score = recommendations[0]['similarity_score']
        for rec in recommendations[1:]:
            assert first_score >= rec['similarity_score'], (
                f"First recommendation score {first_score} is not the highest"
            )


# Feature: movie-recommendation-system, Property 12: Minimum recommendation count
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=6, max_value=100),
    selected_movie_idx=st.integers(min_value=0, max_value=99),
    seed=st.integers(min_value=0, max_value=10000)
)
def test_property_minimum_recommendation_count(num_movies, selected_movie_idx, seed):
    """
    Property 12: Minimum Recommendation Count
    
    **Validates: Requirements 6.4**
    
    For any dataset with at least 6 movies, requesting recommendations for 
    any movie should return at least 5 recommendations.
    
    This test verifies that:
    1. When requesting 5 recommendations from a dataset with 6+ movies, at least 5 are returned
    2. The system can provide the minimum required number of recommendations
    3. This property holds for any movie in the dataset
    4. This property holds for datasets of various sizes (>= 6 movies)
    """
    # Ensure selected_movie_idx is within bounds
    selected_movie_idx = selected_movie_idx % num_movies
    
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': [f'Movie_{i}' for i in range(num_movies)],
        'movie_id': list(range(1, num_movies + 1))
    })
    
    # Generate random similarity matrix
    similarity_matrix = np.random.rand(num_movies, num_movies)
    
    # Make matrix symmetric
    similarity_matrix = (similarity_matrix + similarity_matrix.T) / 2
    
    # Set diagonal to 1.0 (self-similarity)
    np.fill_diagonal(similarity_matrix, 1.0)
    
    # Get the selected movie title
    selected_movie_title = df.iloc[selected_movie_idx]['title']
    
    # Request 5 recommendations
    recommendations = recommend_movies(
        selected_movie_title, 
        similarity_matrix, 
        df, 
        n=5
    )
    
    # Property verification 1: Should return at least 5 recommendations
    assert len(recommendations) >= 5, (
        f"Expected at least 5 recommendations for dataset with {num_movies} movies, "
        f"got {len(recommendations)}"
    )
    
    # Property verification 2: Should return exactly 5 recommendations (since we have enough movies)
    assert len(recommendations) == 5, (
        f"Expected exactly 5 recommendations for dataset with {num_movies} movies, "
        f"got {len(recommendations)}"
    )
    
    # Property verification 3: All recommendations should be valid
    for rec in recommendations:
        assert 'title' in rec, "Recommendation missing 'title' field"
        assert 'movie_id' in rec, "Recommendation missing 'movie_id' field"
        assert 'similarity_score' in rec, "Recommendation missing 'similarity_score' field"
    
    # Property verification 4: All recommendations should be unique
    rec_titles = [rec['title'] for rec in recommendations]
    assert len(rec_titles) == len(set(rec_titles)), (
        f"Recommendations contain duplicates: {rec_titles}"
    )
    
    # Property verification 5: Selected movie should not be in recommendations
    assert selected_movie_title not in rec_titles, (
        f"Selected movie '{selected_movie_title}' found in recommendations"
    )


# Edge case: Exactly 6 movies (minimum for property 12)
def test_property_minimum_recommendation_count_edge_case_six_movies():
    """
    Property 12 (Edge Case): Minimum Recommendation Count with Exactly 6 Movies
    
    **Validates: Requirements 6.4**
    
    For a dataset with exactly 6 movies (the minimum), requesting recommendations 
    should return exactly 5 recommendations (all movies except the selected one).
    """
    num_movies = 6
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': [f'Movie_{i}' for i in range(num_movies)],
        'movie_id': list(range(1, num_movies + 1))
    })
    
    # Generate similarity matrix
    np.random.seed(42)
    similarity_matrix = np.random.rand(num_movies, num_movies)
    similarity_matrix = (similarity_matrix + similarity_matrix.T) / 2
    np.fill_diagonal(similarity_matrix, 1.0)
    
    # Test for each movie in the dataset
    for selected_idx in range(num_movies):
        selected_movie_title = df.iloc[selected_idx]['title']
        
        # Request 5 recommendations
        recommendations = recommend_movies(
            selected_movie_title, 
            similarity_matrix, 
            df, 
            n=5
        )
        
        # Should return exactly 5 recommendations
        assert len(recommendations) == 5, (
            f"Expected exactly 5 recommendations for movie '{selected_movie_title}', "
            f"got {len(recommendations)}"
        )
        
        # Should not include selected movie
        rec_titles = [rec['title'] for rec in recommendations]
        assert selected_movie_title not in rec_titles


# Edge case: Requesting more recommendations than available
@settings(max_examples=50)
@given(
    num_movies=st.integers(min_value=6, max_value=20),
    selected_movie_idx=st.integers(min_value=0, max_value=19),
    seed=st.integers(min_value=0, max_value=10000)
)
def test_property_recommendation_count_with_excessive_request(num_movies, selected_movie_idx, seed):
    """
    Property 12 (Edge Case): Recommendation Count When Requesting More Than Available
    
    **Validates: Requirements 6.4**
    
    When requesting more recommendations than available movies (excluding selected movie),
    the system should return all available movies without error.
    """
    # Ensure selected_movie_idx is within bounds
    selected_movie_idx = selected_movie_idx % num_movies
    
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': [f'Movie_{i}' for i in range(num_movies)],
        'movie_id': list(range(1, num_movies + 1))
    })
    
    # Generate similarity matrix
    similarity_matrix = np.random.rand(num_movies, num_movies)
    similarity_matrix = (similarity_matrix + similarity_matrix.T) / 2
    np.fill_diagonal(similarity_matrix, 1.0)
    
    # Get the selected movie title
    selected_movie_title = df.iloc[selected_movie_idx]['title']
    
    # Request more recommendations than available (e.g., 100)
    recommendations = recommend_movies(
        selected_movie_title, 
        similarity_matrix, 
        df, 
        n=100
    )
    
    # Should return all available movies (excluding selected movie)
    expected_count = num_movies - 1
    assert len(recommendations) == expected_count, (
        f"Expected {expected_count} recommendations (all movies except selected), "
        f"got {len(recommendations)}"
    )
    
    # Should still be sorted by similarity
    scores = [rec['similarity_score'] for rec in recommendations]
    assert scores == sorted(scores, reverse=True), (
        "Recommendations not sorted by similarity when requesting more than available"
    )
