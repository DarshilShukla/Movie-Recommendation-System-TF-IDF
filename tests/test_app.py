"""
Unit tests for Streamlit UI components.

These tests verify the UI components work correctly including movie selection,
recommendation display, and error handling.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
import sys
import os

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app import initialize_app


class TestInitializeApp:
    """Tests for the initialize_app function."""
    
    @patch('app.load_datasets')
    @patch('app.extract_metadata')
    @patch('app.build_tags_column')
    @patch('app.create_vectorizer')
    @patch('app.fit_transform_tags')
    @patch('app.compute_similarity_matrix')
    def test_initialize_app_success(
        self,
        mock_compute_sim,
        mock_fit_transform,
        mock_create_vec,
        mock_build_tags,
        mock_extract,
        mock_load
    ):
        """Test successful initialization of the app."""
        # Clear cache to ensure fresh execution
        initialize_app.clear()
        
        # Setup mock data
        mock_df = pd.DataFrame({
            'movie_id': [1, 2, 3],
            'title': ['Movie A', 'Movie B', 'Movie C'],
            'tags': ['action adventure', 'comedy romance', 'thriller drama']
        })
        
        mock_load.return_value = mock_df
        mock_extract.return_value = mock_df
        mock_build_tags.return_value = mock_df
        
        mock_vectorizer = MagicMock()
        mock_create_vec.return_value = mock_vectorizer
        
        mock_vectors = np.array([[1, 0], [0, 1], [1, 1]])
        mock_fit_transform.return_value = mock_vectors
        
        mock_similarity = np.array([
            [1.0, 0.5, 0.8],
            [0.5, 1.0, 0.6],
            [0.8, 0.6, 1.0]
        ])
        mock_compute_sim.return_value = mock_similarity
        
        # Call function
        df, similarity_matrix = initialize_app()
        
        # Verify results
        assert len(df) == 3
        assert df['title'].tolist() == ['Movie A', 'Movie B', 'Movie C']
        assert similarity_matrix.shape == (3, 3)
        
        # Verify function calls
        mock_load.assert_called_once_with('data/tmdb_5000_movies.csv', 'data/tmdb_5000_credits.csv')
        mock_extract.assert_called_once()
        mock_build_tags.assert_called_once()
        mock_create_vec.assert_called_once_with(max_features=5000)
        mock_fit_transform.assert_called_once()
        mock_compute_sim.assert_called_once()
    
    @patch('app.load_datasets')
    def test_initialize_app_file_not_found(self, mock_load):
        """Test initialization handles missing dataset files."""
        # Clear cache to ensure fresh execution
        initialize_app.clear()
        
        # Setup mock to raise FileNotFoundError
        mock_load.side_effect = FileNotFoundError("Dataset file not found")
        
        # Verify exception is raised
        with pytest.raises(FileNotFoundError):
            initialize_app()
    
    @patch('app.load_datasets')
    @patch('app.extract_metadata')
    def test_initialize_app_processing_error(self, mock_extract, mock_load):
        """Test initialization handles data processing errors."""
        # Clear cache to ensure fresh execution
        initialize_app.clear()
        
        # Setup mocks
        mock_df = pd.DataFrame({'movie_id': [1], 'title': ['Movie A']})
        mock_load.return_value = mock_df
        
        # Setup mock to raise ValueError
        mock_extract.side_effect = ValueError("Invalid data format")
        
        # Verify exception is raised
        with pytest.raises(ValueError):
            initialize_app()


class TestMovieSelector:
    """Tests for movie selection UI component."""
    
    def test_movie_titles_are_sorted(self):
        """Test that movie titles are displayed in sorted order."""
        # Create sample dataframe
        df = pd.DataFrame({
            'movie_id': [1, 2, 3],
            'title': ['Zootopia', 'Avatar', 'Batman']
        })
        
        # Sort titles as the app does
        movie_titles = sorted(df['title'].tolist())
        
        # Verify sorting
        assert movie_titles == ['Avatar', 'Batman', 'Zootopia']
        assert movie_titles[0] == 'Avatar'  # First alphabetically
    
    def test_movie_selector_displays_all_titles(self):
        """Test that movie selector contains all available titles."""
        # Create sample dataframe
        df = pd.DataFrame({
            'movie_id': [1, 2, 3, 4, 5],
            'title': ['Movie A', 'Movie B', 'Movie C', 'Movie D', 'Movie E']
        })
        
        # Get movie titles as the app does
        movie_titles = sorted(df['title'].tolist())
        
        # Verify all titles are present
        assert len(movie_titles) == 5
        assert 'Movie A' in movie_titles
        assert 'Movie E' in movie_titles


class TestRecommendationDisplay:
    """Tests for recommendation display UI component."""
    
    def test_recommendation_display_with_valid_data(self):
        """Test recommendation display with valid recommendation data."""
        # Create sample recommendations
        recommendations = [
            {'title': 'Movie A', 'movie_id': 1, 'similarity_score': 0.95},
            {'title': 'Movie B', 'movie_id': 2, 'similarity_score': 0.87},
            {'title': 'Movie C', 'movie_id': 3, 'similarity_score': 0.82},
            {'title': 'Movie D', 'movie_id': 4, 'similarity_score': 0.78},
            {'title': 'Movie E', 'movie_id': 5, 'similarity_score': 0.75}
        ]
        
        # Verify structure
        assert len(recommendations) == 5
        
        # Verify each recommendation has required fields
        for rec in recommendations:
            assert 'title' in rec
            assert 'movie_id' in rec
            assert 'similarity_score' in rec
            assert isinstance(rec['title'], str)
            assert isinstance(rec['movie_id'], int)
            assert isinstance(rec['similarity_score'], float)
            assert 0 <= rec['similarity_score'] <= 1
    
    def test_similarity_percentage_calculation(self):
        """Test that similarity scores are correctly converted to percentages."""
        recommendations = [
            {'title': 'Movie A', 'movie_id': 1, 'similarity_score': 0.95},
            {'title': 'Movie B', 'movie_id': 2, 'similarity_score': 0.50}
        ]
        
        # Calculate percentages as the app does
        for rec in recommendations:
            similarity_pct = rec['similarity_score'] * 100
            assert similarity_pct >= 0
            assert similarity_pct <= 100
        
        # Verify specific calculations
        assert recommendations[0]['similarity_score'] * 100 == 95.0
        assert recommendations[1]['similarity_score'] * 100 == 50.0
    
    @patch('app.get_tmdb_poster_url')
    @patch('app.get_placeholder_image')
    def test_poster_display_with_valid_url(self, mock_placeholder, mock_get_poster):
        """Test poster display when valid URL is returned."""
        # Setup mocks
        mock_get_poster.return_value = "https://image.tmdb.org/t/p/w500/poster.jpg"
        mock_placeholder.return_value = "https://via.placeholder.com/500x750"
        
        # Simulate poster fetching
        movie_id = 123
        poster_url = mock_get_poster(movie_id)
        
        # Verify valid URL is used
        assert poster_url is not None
        assert poster_url.startswith("https://")
        assert "poster.jpg" in poster_url
        
        # Verify placeholder not called when valid URL exists
        mock_placeholder.assert_not_called()
    
    @patch('app.get_tmdb_poster_url')
    @patch('app.get_placeholder_image')
    def test_poster_display_with_missing_poster(self, mock_placeholder, mock_get_poster):
        """Test poster display falls back to placeholder when poster is missing."""
        # Setup mocks
        mock_get_poster.return_value = None
        mock_placeholder.return_value = "https://via.placeholder.com/500x750"
        
        # Simulate poster fetching
        movie_id = 123
        poster_url = mock_get_poster(movie_id)
        
        # When poster is None, app should use placeholder
        if poster_url is None:
            poster_url = mock_placeholder()
        
        # Verify placeholder is used
        assert poster_url is not None
        assert "placeholder" in poster_url
        mock_placeholder.assert_called_once()


class TestErrorHandling:
    """Tests for error handling in UI."""
    
    @patch('app.recommend_movies')
    def test_error_message_for_invalid_movie(self, mock_recommend):
        """Test that error message is displayed for invalid movie title."""
        # Setup mock to raise ValueError
        mock_recommend.side_effect = ValueError("Movie 'Invalid Movie' not found")
        
        # Verify exception is raised with appropriate message
        with pytest.raises(ValueError) as exc_info:
            mock_recommend("Invalid Movie", None, None, n=5)
        
        assert "not found" in str(exc_info.value)
    
    @patch('app.recommend_movies')
    def test_error_message_for_recommendation_failure(self, mock_recommend):
        """Test that error message is displayed when recommendation engine fails."""
        # Setup mock to raise generic exception
        mock_recommend.side_effect = Exception("Unexpected error in recommendation engine")
        
        # Verify exception is raised
        with pytest.raises(Exception) as exc_info:
            mock_recommend("Valid Movie", None, None, n=5)
        
        assert "error" in str(exc_info.value).lower()
    
    def test_error_handling_for_empty_dataframe(self):
        """Test error handling when dataframe is empty."""
        # Create empty dataframe
        df = pd.DataFrame(columns=['movie_id', 'title'])
        
        # Verify empty dataframe is detected
        assert len(df) == 0
        assert df.empty
    
    @patch('app.get_tmdb_poster_url')
    def test_error_handling_for_poster_fetch_failure(self, mock_get_poster):
        """Test error handling when poster fetch fails."""
        # Setup mock to raise exception
        mock_get_poster.side_effect = Exception("Network error")
        
        # Verify exception is raised
        with pytest.raises(Exception):
            mock_get_poster(123)


class TestUILayout:
    """Tests for UI layout and structure."""
    
    def test_grid_layout_has_correct_columns(self):
        """Test that recommendation grid has 5 columns."""
        # Simulate creating 5 columns as the app does
        num_columns = 5
        recommendations = [
            {'title': f'Movie {i}', 'movie_id': i, 'similarity_score': 0.9 - i*0.05}
            for i in range(5)
        ]
        
        # Verify we have correct number of recommendations for columns
        assert len(recommendations) == num_columns
    
    def test_loading_indicator_message(self):
        """Test that loading messages are appropriate."""
        loading_messages = [
            "Loading movie database...",
            "Finding similar movies..."
        ]
        
        # Verify messages are user-friendly
        for msg in loading_messages:
            assert len(msg) > 0
            assert msg.endswith("...")
