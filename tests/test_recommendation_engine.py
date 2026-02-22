"""
Unit tests for recommendation engine module.
"""

import pytest
import numpy as np
from scipy.sparse import csr_matrix
from src.recommendation_engine import compute_similarity_matrix


def test_compute_similarity_matrix_with_sample_vectors():
    """Test similarity computation with sample vectors."""
    # Create simple vectors
    vectors = csr_matrix([
        [1, 0, 1, 0],
        [1, 1, 0, 0],
        [0, 1, 0, 1]
    ])
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Check output shape
    assert similarity_matrix.shape == (3, 3)
    
    # Check it's a numpy array
    assert isinstance(similarity_matrix, np.ndarray)


def test_similarity_matrix_diagonal_is_one():
    """Test that diagonal elements (self-similarity) are 1.0."""
    vectors = csr_matrix([
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 0]
    ])
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Diagonal should be 1.0 (movie is identical to itself)
    for i in range(similarity_matrix.shape[0]):
        assert np.isclose(similarity_matrix[i, i], 1.0)


def test_similarity_matrix_is_symmetric():
    """Test that similarity matrix is symmetric."""
    vectors = csr_matrix([
        [1, 0, 1, 0],
        [1, 1, 0, 0],
        [0, 1, 0, 1]
    ])
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Matrix should be symmetric: sim(i,j) == sim(j,i)
    assert np.allclose(similarity_matrix, similarity_matrix.T)


def test_similarity_scores_in_valid_range():
    """Test that similarity scores are in valid range [-1, 1]."""
    vectors = csr_matrix([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [0, 0, 1]
    ])
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # All scores should be in range [-1, 1]
    assert np.all(similarity_matrix >= -1.0)
    assert np.all(similarity_matrix <= 1.0)


def test_identical_vectors_have_similarity_one():
    """Test that identical vectors have similarity score of 1.0."""
    vectors = csr_matrix([
        [1, 2, 3],
        [1, 2, 3],  # Identical to first
        [4, 5, 6]
    ])
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # First two movies should have similarity 1.0
    assert np.isclose(similarity_matrix[0, 1], 1.0)
    assert np.isclose(similarity_matrix[1, 0], 1.0)


def test_orthogonal_vectors_have_similarity_zero():
    """Test that orthogonal vectors have similarity score of 0.0."""
    vectors = csr_matrix([
        [1, 0, 0],
        [0, 1, 0]  # Orthogonal to first
    ])
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Orthogonal vectors should have similarity 0.0
    assert np.isclose(similarity_matrix[0, 1], 0.0)
    assert np.isclose(similarity_matrix[1, 0], 0.0)


def test_similarity_matrix_with_single_movie():
    """Test similarity computation with a single movie (edge case)."""
    vectors = csr_matrix([[1, 2, 3]])
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Should produce 1x1 matrix
    assert similarity_matrix.shape == (1, 1)
    
    # Single movie should have similarity 1.0 with itself
    assert np.isclose(similarity_matrix[0, 0], 1.0)


def test_similarity_matrix_with_zero_vectors():
    """Test handling of zero vectors (edge case)."""
    vectors = csr_matrix([
        [1, 2, 3],
        [0, 0, 0],  # Zero vector
        [4, 5, 6]
    ])
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Should still produce valid matrix
    assert similarity_matrix.shape == (3, 3)
    
    # Zero vector similarities should be 0.0 (or NaN handled as 0)
    # Note: cosine_similarity handles zero vectors by returning 0
    assert similarity_matrix[1, 0] == 0.0
    assert similarity_matrix[1, 2] == 0.0


def test_similarity_matrix_completeness():
    """Test that similarity matrix has entries for all movie pairs."""
    n_movies = 5
    vectors = csr_matrix(np.random.rand(n_movies, 10))
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Should have n_movies x n_movies entries
    assert similarity_matrix.shape == (n_movies, n_movies)
    
    # No NaN values
    assert not np.any(np.isnan(similarity_matrix))


def test_similarity_with_realistic_movie_vectors():
    """Test similarity computation with realistic sparse movie vectors."""
    # Simulate realistic movie vectors (sparse, high-dimensional)
    vectors = csr_matrix([
        [1, 0, 1, 0, 0, 1, 0, 0],  # Action movie
        [1, 0, 1, 0, 0, 1, 0, 1],  # Similar action movie
        [0, 1, 0, 1, 1, 0, 0, 0],  # Comedy movie
    ])
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # First two movies should be more similar to each other
    # than either is to the third movie
    sim_01 = similarity_matrix[0, 1]
    sim_02 = similarity_matrix[0, 2]
    sim_12 = similarity_matrix[1, 2]
    
    assert sim_01 > sim_02
    assert sim_01 > sim_12


def test_similarity_matrix_with_large_dataset():
    """Test similarity computation with larger dataset."""
    n_movies = 100
    n_features = 50
    
    # Create random sparse vectors
    vectors = csr_matrix(np.random.rand(n_movies, n_features))
    
    similarity_matrix = compute_similarity_matrix(vectors)
    
    # Check shape
    assert similarity_matrix.shape == (n_movies, n_movies)
    
    # Check properties (with tolerance for floating-point precision)
    assert np.all(similarity_matrix >= -1.0)
    assert np.all(similarity_matrix <= 1.0 + 1e-10)  # Allow small floating-point error
    assert np.allclose(similarity_matrix, similarity_matrix.T)
    
    # Check diagonal
    for i in range(n_movies):
        assert np.isclose(similarity_matrix[i, i], 1.0)



# Tests for recommendation functions

def test_get_movie_index_with_valid_title():
    """Test getting movie index for a valid title."""
    import pandas as pd
    from src.recommendation_engine import get_movie_index
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': ['Avatar', 'Titanic', 'Inception', 'The Matrix'],
        'movie_id': [1, 2, 3, 4]
    })
    
    # Test finding a movie
    idx = get_movie_index('Inception', df)
    assert idx == 2
    assert df.iloc[idx]['title'] == 'Inception'


def test_get_movie_index_with_invalid_title():
    """Test error handling for invalid movie title."""
    import pandas as pd
    from src.recommendation_engine import get_movie_index
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': ['Avatar', 'Titanic', 'Inception'],
        'movie_id': [1, 2, 3]
    })
    
    # Test with non-existent movie
    with pytest.raises(ValueError) as exc_info:
        get_movie_index('NonExistentMovie', df)
    
    # Check error message is helpful
    error_msg = str(exc_info.value)
    assert 'NonExistentMovie' in error_msg
    assert 'not found' in error_msg
    assert 'Avatar' in error_msg  # Should suggest available movies


def test_recommend_movies_basic():
    """Test basic recommendation generation."""
    import pandas as pd
    from src.recommendation_engine import recommend_movies
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': ['Movie A', 'Movie B', 'Movie C', 'Movie D', 'Movie E'],
        'movie_id': [1, 2, 3, 4, 5]
    })
    
    # Create sample similarity matrix
    # Movie A (index 0) is most similar to Movie B, then C, then D, then E
    similarity_matrix = np.array([
        [1.0, 0.9, 0.7, 0.5, 0.3],  # Movie A similarities
        [0.9, 1.0, 0.6, 0.4, 0.2],  # Movie B similarities
        [0.7, 0.6, 1.0, 0.8, 0.4],  # Movie C similarities
        [0.5, 0.4, 0.8, 1.0, 0.6],  # Movie D similarities
        [0.3, 0.2, 0.4, 0.6, 1.0]   # Movie E similarities
    ])
    
    # Get recommendations for Movie A
    recommendations = recommend_movies('Movie A', similarity_matrix, df, n=3)
    
    # Should return 3 recommendations
    assert len(recommendations) == 3
    
    # Should be sorted by similarity (descending)
    assert recommendations[0]['title'] == 'Movie B'  # 0.9 similarity
    assert recommendations[1]['title'] == 'Movie C'  # 0.7 similarity
    assert recommendations[2]['title'] == 'Movie D'  # 0.5 similarity
    
    # Check structure of recommendations
    for rec in recommendations:
        assert 'title' in rec
        assert 'movie_id' in rec
        assert 'similarity_score' in rec


def test_recommend_movies_excludes_selected_movie():
    """Test that selected movie is excluded from recommendations."""
    import pandas as pd
    from src.recommendation_engine import recommend_movies
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': ['Movie A', 'Movie B', 'Movie C'],
        'movie_id': [1, 2, 3]
    })
    
    # Create similarity matrix
    similarity_matrix = np.array([
        [1.0, 0.8, 0.6],
        [0.8, 1.0, 0.7],
        [0.6, 0.7, 1.0]
    ])
    
    # Get recommendations for Movie A
    recommendations = recommend_movies('Movie A', similarity_matrix, df, n=5)
    
    # Movie A should not be in recommendations
    rec_titles = [rec['title'] for rec in recommendations]
    assert 'Movie A' not in rec_titles


def test_recommend_movies_sorted_by_similarity():
    """Test that recommendations are sorted by similarity score (descending)."""
    import pandas as pd
    from src.recommendation_engine import recommend_movies
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': ['Movie A', 'Movie B', 'Movie C', 'Movie D'],
        'movie_id': [1, 2, 3, 4]
    })
    
    # Create similarity matrix with known scores
    similarity_matrix = np.array([
        [1.0, 0.5, 0.9, 0.3],  # Movie A: B=0.5, C=0.9, D=0.3
        [0.5, 1.0, 0.4, 0.6],
        [0.9, 0.4, 1.0, 0.2],
        [0.3, 0.6, 0.2, 1.0]
    ])
    
    # Get recommendations for Movie A
    recommendations = recommend_movies('Movie A', similarity_matrix, df, n=3)
    
    # Check scores are in descending order
    scores = [rec['similarity_score'] for rec in recommendations]
    assert scores == sorted(scores, reverse=True)
    
    # Check specific order: C (0.9), B (0.5), D (0.3)
    assert recommendations[0]['title'] == 'Movie C'
    assert recommendations[0]['similarity_score'] == 0.9
    assert recommendations[1]['title'] == 'Movie B'
    assert recommendations[1]['similarity_score'] == 0.5
    assert recommendations[2]['title'] == 'Movie D'
    assert recommendations[2]['similarity_score'] == 0.3


def test_recommend_movies_with_small_dataset():
    """Test recommendations with small dataset (edge case)."""
    import pandas as pd
    from src.recommendation_engine import recommend_movies
    
    # Create small DataFrame with only 3 movies
    df = pd.DataFrame({
        'title': ['Movie A', 'Movie B', 'Movie C'],
        'movie_id': [1, 2, 3]
    })
    
    # Create similarity matrix
    similarity_matrix = np.array([
        [1.0, 0.8, 0.6],
        [0.8, 1.0, 0.7],
        [0.6, 0.7, 1.0]
    ])
    
    # Request 5 recommendations but only 2 are available (excluding selected movie)
    recommendations = recommend_movies('Movie A', similarity_matrix, df, n=5)
    
    # Should return only 2 recommendations (all available movies except Movie A)
    assert len(recommendations) == 2
    assert recommendations[0]['title'] == 'Movie B'
    assert recommendations[1]['title'] == 'Movie C'


def test_recommend_movies_with_invalid_title():
    """Test error handling when movie title not found."""
    import pandas as pd
    from src.recommendation_engine import recommend_movies
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': ['Movie A', 'Movie B', 'Movie C'],
        'movie_id': [1, 2, 3]
    })
    
    # Create similarity matrix
    similarity_matrix = np.array([
        [1.0, 0.8, 0.6],
        [0.8, 1.0, 0.7],
        [0.6, 0.7, 1.0]
    ])
    
    # Test with non-existent movie
    with pytest.raises(ValueError) as exc_info:
        recommend_movies('NonExistent Movie', similarity_matrix, df, n=5)
    
    # Check error message
    error_msg = str(exc_info.value)
    assert 'NonExistent Movie' in error_msg
    assert 'not found' in error_msg


def test_recommend_movies_returns_correct_structure():
    """Test that recommendations have correct structure with all required fields."""
    import pandas as pd
    from src.recommendation_engine import recommend_movies
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'title': ['Movie A', 'Movie B', 'Movie C', 'Movie D'],
        'movie_id': [101, 102, 103, 104]
    })
    
    # Create similarity matrix
    similarity_matrix = np.array([
        [1.0, 0.8, 0.6, 0.4],
        [0.8, 1.0, 0.7, 0.5],
        [0.6, 0.7, 1.0, 0.3],
        [0.4, 0.5, 0.3, 1.0]
    ])
    
    # Get recommendations
    recommendations = recommend_movies('Movie A', similarity_matrix, df, n=2)
    
    # Check each recommendation has required fields
    for rec in recommendations:
        assert 'title' in rec
        assert 'movie_id' in rec
        assert 'similarity_score' in rec
        
        # Check types
        assert isinstance(rec['title'], str)
        assert isinstance(rec['movie_id'], (int, np.integer))
        assert isinstance(rec['similarity_score'], float)
        
        # Check similarity score is valid
        assert 0.0 <= rec['similarity_score'] <= 1.0
    
    # Check specific values
    assert recommendations[0]['title'] == 'Movie B'
    assert recommendations[0]['movie_id'] == 102
    assert recommendations[0]['similarity_score'] == 0.8
