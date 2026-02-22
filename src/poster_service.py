"""
Poster Service Module

This module provides functionality to retrieve movie poster images from the TMDB API.
It includes error handling for network failures and provides fallback placeholder images.
"""

import os
import logging
from typing import Optional
import requests

logger = logging.getLogger(__name__)

# TMDB API configuration
TMDB_API_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"
PLACEHOLDER_IMAGE_URL = "https://via.placeholder.com/500x750?text=No+Poster+Available"
DEFAULT_TIMEOUT = 5  # seconds


def get_tmdb_poster_url(movie_id: int, api_key: Optional[str] = None, timeout: int = DEFAULT_TIMEOUT) -> Optional[str]:
    """
    Retrieve poster URL from TMDB API.
    
    Args:
        movie_id: TMDB movie ID
        api_key: TMDB API key (if None, reads from TMDB_API_KEY environment variable)
        timeout: Request timeout in seconds (default: 5)
    
    Returns:
        Full poster URL or None if not available
    
    Raises:
        ValueError: If API key is not provided and not found in environment
    """
    # Get API key from parameter or environment variable
    if api_key is None:
        api_key = os.environ.get('TMDB_API_KEY')
    
    if not api_key:
        logger.error("TMDB API key not provided and TMDB_API_KEY environment variable not set")
        raise ValueError("TMDB API key is required. Set TMDB_API_KEY environment variable or pass api_key parameter.")
    
    try:
        # Construct API endpoint
        endpoint = f"{TMDB_API_BASE_URL}/movie/{movie_id}"
        params = {"api_key": api_key}
        
        # Make API request with timeout
        logger.debug(f"Fetching poster for movie_id: {movie_id}")
        response = requests.get(endpoint, params=params, timeout=timeout)
        response.raise_for_status()
        
        # Parse response
        data = response.json()
        poster_path = data.get('poster_path')
        
        if poster_path:
            full_url = f"{TMDB_IMAGE_BASE_URL}{poster_path}"
            logger.debug(f"Successfully retrieved poster URL: {full_url}")
            return full_url
        else:
            logger.warning(f"No poster_path found for movie_id: {movie_id}")
            return None
            
    except requests.exceptions.Timeout:
        logger.error(f"Timeout while fetching poster for movie_id: {movie_id}")
        return None
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Connection error while fetching poster for movie_id: {movie_id}: {str(e)}")
        return None
    except requests.exceptions.HTTPError as e:
        logger.error(f"HTTP error while fetching poster for movie_id: {movie_id}: {str(e)}")
        return None
    except requests.exceptions.RequestException as e:
        logger.error(f"Request error while fetching poster for movie_id: {movie_id}: {str(e)}")
        return None
    except (KeyError, ValueError) as e:
        logger.error(f"Error parsing response for movie_id: {movie_id}: {str(e)}")
        return None


def get_placeholder_image() -> str:
    """
    Return placeholder image URL for missing posters.
    
    Returns:
        URL of placeholder image
    """
    return PLACEHOLDER_IMAGE_URL
