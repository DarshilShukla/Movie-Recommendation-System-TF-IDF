"""
Example usage of the poster_service module.

This demonstrates how to use the poster service to fetch movie posters
from the TMDB API with proper error handling.
"""

import os
from src.poster_service import get_tmdb_poster_url, get_placeholder_image

# Example 1: Fetch poster with API key from environment
# Set environment variable: export TMDB_API_KEY='your_api_key_here'
def example_with_env_key():
    """Example using API key from environment variable."""
    movie_id = 550  # Fight Club
    
    try:
        poster_url = get_tmdb_poster_url(movie_id)
        if poster_url:
            print(f"Poster URL: {poster_url}")
        else:
            print("No poster available, using placeholder")
            print(f"Placeholder: {get_placeholder_image()}")
    except ValueError as e:
        print(f"Error: {e}")
        print("Please set TMDB_API_KEY environment variable")


# Example 2: Fetch poster with explicit API key
def example_with_explicit_key():
    """Example using explicit API key parameter."""
    movie_id = 550  # Fight Club
    api_key = "your_api_key_here"  # Replace with actual key
    
    poster_url = get_tmdb_poster_url(movie_id, api_key=api_key)
    if poster_url:
        print(f"Poster URL: {poster_url}")
    else:
        print("No poster available, using placeholder")
        print(f"Placeholder: {get_placeholder_image()}")


# Example 3: Handle multiple movies with fallback
def example_batch_fetch():
    """Example fetching posters for multiple movies."""
    movie_ids = [550, 680, 13, 120, 155]  # Various movie IDs
    
    for movie_id in movie_ids:
        poster_url = get_tmdb_poster_url(movie_id, api_key="your_key")
        display_url = poster_url if poster_url else get_placeholder_image()
        print(f"Movie {movie_id}: {display_url}")


if __name__ == "__main__":
    print("Poster Service Examples")
    print("=" * 50)
    print("\nExample 1: Using environment variable")
    example_with_env_key()
    
    print("\n" + "=" * 50)
    print("\nExample 2: Using explicit API key")
    # Uncomment to run: example_with_explicit_key()
    
    print("\n" + "=" * 50)
    print("\nExample 3: Batch fetch with fallback")
    # Uncomment to run: example_batch_fetch()
