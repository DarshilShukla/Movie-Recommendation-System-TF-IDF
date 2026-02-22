"""
Unit tests for poster_service module.
"""

import os
import pytest
from unittest.mock import patch, Mock
import requests
from src.poster_service import (
    get_tmdb_poster_url,
    get_placeholder_image,
    PLACEHOLDER_IMAGE_URL,
    TMDB_IMAGE_BASE_URL
)


class TestGetTmdbPosterUrl:
    """Tests for get_tmdb_poster_url function."""
    
    def test_successful_poster_retrieval(self):
        """Test poster retrieval with valid movie ID and API response."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            'poster_path': '/abc123.jpg'
        }
        
        with patch('requests.get', return_value=mock_response):
            result = get_tmdb_poster_url(550, api_key='test_key')
            
        expected_url = f"{TMDB_IMAGE_BASE_URL}/abc123.jpg"
        assert result == expected_url
    
    def test_no_poster_path_in_response(self):
        """Test handling when API response has no poster_path."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {}
        
        with patch('requests.get', return_value=mock_response):
            result = get_tmdb_poster_url(550, api_key='test_key')
            
        assert result is None
    
    def test_api_key_from_environment(self):
        """Test that API key is read from environment variable."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {'poster_path': '/test.jpg'}
        
        with patch.dict(os.environ, {'TMDB_API_KEY': 'env_key'}):
            with patch('requests.get', return_value=mock_response) as mock_get:
                result = get_tmdb_poster_url(550)
                
                # Verify the API key from environment was used
                call_args = mock_get.call_args
                assert call_args[1]['params']['api_key'] == 'env_key'
                assert result is not None
    
    def test_missing_api_key_raises_error(self):
        """Test that missing API key raises ValueError."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="TMDB API key is required"):
                get_tmdb_poster_url(550)
    
    def test_timeout_handling(self):
        """Test handling of request timeout."""
        with patch('requests.get', side_effect=requests.exceptions.Timeout):
            result = get_tmdb_poster_url(550, api_key='test_key')
            
        assert result is None
    
    def test_connection_error_handling(self):
        """Test handling of connection errors."""
        with patch('requests.get', side_effect=requests.exceptions.ConnectionError):
            result = get_tmdb_poster_url(550, api_key='test_key')
            
        assert result is None
    
    def test_http_error_handling(self):
        """Test handling of HTTP errors (e.g., 404, 500)."""
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError
        
        with patch('requests.get', return_value=mock_response):
            result = get_tmdb_poster_url(550, api_key='test_key')
            
        assert result is None
    
    def test_json_parsing_error_handling(self):
        """Test handling of JSON parsing errors."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.side_effect = ValueError("Invalid JSON")
        
        with patch('requests.get', return_value=mock_response):
            result = get_tmdb_poster_url(550, api_key='test_key')
            
        assert result is None
    
    def test_custom_timeout(self):
        """Test that custom timeout is passed to requests."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {'poster_path': '/test.jpg'}
        
        with patch('requests.get', return_value=mock_response) as mock_get:
            get_tmdb_poster_url(550, api_key='test_key', timeout=10)
            
            # Verify custom timeout was used
            call_args = mock_get.call_args
            assert call_args[1]['timeout'] == 10


class TestGetPlaceholderImage:
    """Tests for get_placeholder_image function."""
    
    def test_returns_placeholder_url(self):
        """Test that placeholder URL is returned."""
        result = get_placeholder_image()
        assert result == PLACEHOLDER_IMAGE_URL
        assert isinstance(result, str)
        assert len(result) > 0
