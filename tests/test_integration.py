"""
Integration tests for the movie recommendation system.

These tests verify the end-to-end flow from movie selection to recommendations
using a sample dataset. They validate that all components work together correctly.

Validates: All requirements
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os
from pathlib import Path

# Import all components
from src.data_processor import load_datasets, extract_metadata, build_tags_column
from src.vectorizer import create_vectorizer, fit_transform_tags
from src.recommendation_engine import compute_similarity_matrix, recommend_movies
from src.poster_service import get_tmdb_poster_url, get_placeholder_image


class TestEndToEndFlow:
    """Integration tests for complete recommendation pipeline."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        # Create sample movies data
        movies_data = {
            'movie_id': [1, 2, 3, 4, 5],
            'title': ['Avatar', 'Aliens', 'Titanic', 'The Terminator', 'Inception'],
            'genres': [
                '[{"name": "Action"}, {"name": "Adventure"}, {"name": "Science Fiction"}]',
                '[{"name": "Action"}, {"name": "Science Fiction"}, {"name": "Thriller"}]',
                '[{"name": "Drama"}, {"name": "Romance"}]',
                '[{"name": "Action"}, {"name": "Science Fiction"}]',
                '[{"name": "Action"}, {"name": "Science Fiction"}, {"name": "Thriller"}]'
            ],
            'keywords': [
                '[{"name": "future"}, {"name": "alien"}, {"name": "space"}]',
                '[{"name": "alien"}, {"name": "space"}, {"name": "monster"}]',
                '[{"name": "ship"}, {"name": "ocean"}, {"name": "disaster"}]',
                '[{"name": "cyborg"}, {"name": "future"}, {"name": "time travel"}]',
                '[{"name": "dream"}, {"name": "subconscious"}, {"name": "heist"}]'
            ],
            'overview': [
                'A marine on an alien planet discovers a new world',
                'Crew of a spaceship encounters deadly alien creatures',
                'A ship sinks in the Atlantic Ocean',
                'A cyborg assassin travels back in time',
                'A thief enters dreams to steal secrets'
            ]
        }
        
        # Create sample credits data
        credits_data = {
            'movie_id': [1, 2, 3, 4, 5],
            'cast': [
                '[{"name": "Sam Worthington"}, {"name": "Zoe Saldana"}, {"name": "Sigourney Weaver"}]',
                '[{"name": "Sigourney Weaver"}, {"name": "Michael Biehn"}, {"name": "Lance Henriksen"}]',
                '[{"name": "Leonardo DiCaprio"}, {"name": "Kate Winslet"}, {"name": "Billy Zane"}]',
                '[{"name": "Arnold Schwarzenegger"}, {"name": "Linda Hamilton"}, {"name": "Michael Biehn"}]',
                '[{"name": "Leonardo DiCaprio"}, {"name": "Joseph Gordon Levitt"}, {"name": "Ellen Page"}]'
            ],
            'crew': [
                '[{"name": "James Cameron", "job": "Director"}, {"name": "Jon Landau", "job": "Producer"}]',
                '[{"name": "James Cameron", "job": "Director"}, {"name": "Gale Anne Hurd", "job": "Producer"}]',
                '[{"name": "James Cameron", "job": "Director"}, {"name": "Jon Landau", "job": "Producer"}]',
                '[{"name": "James Cameron", "job": "Director"}, {"name": "Gale Anne Hurd", "job": "Producer"}]',
                '[{"name": "Christopher Nolan", "job": "Director"}, {"name": "Emma Thomas", "job": "Producer"}]'
            ]
        }
        
        return pd.DataFrame(movies_data), pd.DataFrame(credits_data)
    
    def test_complete_pipeline_with_sample_data(self, sample_dataset):
        """
        Test complete pipeline from data loading to recommendations.
        
        This integration test validates the entire workflow:
        1. Load and merge datasets
        2. Extract metadata
        3. Build tags
        4. Vectorize tags
        5. Compute similarity matrix
        6. Generate recommendations
        
        Validates: All requirements
        """
        movies_df, credits_df = sample_dataset
        
        # Write to temporary files
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            credits_df.to_csv(credits_path, index=False)
            
            # Step 1: Load and merge datasets
            df = load_datasets(movies_path, credits_path)
            assert len(df) == 5, "Should load all 5 movies"
            assert 'title' in df.columns
            assert 'cast' in df.columns
            assert 'crew' in df.columns
            
            # Step 2: Extract metadata
            df = extract_metadata(df)
            assert 'genres' in df.columns
            assert 'keywords' in df.columns
            assert 'director' in df.columns
            assert isinstance(df.iloc[0]['genres'], list)
            assert isinstance(df.iloc[0]['cast'], list)
            
            # Step 3: Build tags
            df = build_tags_column(df)
            assert 'tags' in df.columns
            assert all(isinstance(tag, str) for tag in df['tags'])
            assert all(len(tag) > 0 for tag in df['tags'])
            
            # Step 4: Vectorize tags
            vectorizer = create_vectorizer(max_features=100)
            vectors = fit_transform_tags(df['tags'], vectorizer)
            assert vectors.shape[0] == 5, "Should have 5 movie vectors"
            assert vectors.shape[1] <= 100, "Should respect max_features"
            
            # Step 5: Compute similarity matrix
            similarity_matrix = compute_similarity_matrix(vectors)
            assert similarity_matrix.shape == (5, 5)
            assert np.all(similarity_matrix >= -1.0)
            assert np.all(similarity_matrix <= 1.0 + 1e-10)  # Allow small floating-point error
            
            # Step 6: Generate recommendations
            recommendations = recommend_movies('Avatar', similarity_matrix, df, n=3)
            
            # Verify recommendations
            assert len(recommendations) <= 3, "Should return at most 3 recommendations"
            assert all('title' in rec for rec in recommendations)
            assert all('movie_id' in rec for rec in recommendations)
            assert all('similarity_score' in rec for rec in recommendations)
            
            # Verify selected movie is not in recommendations
            rec_titles = [rec['title'] for rec in recommendations]
            assert 'Avatar' not in rec_titles
            
            # Verify recommendations are sorted by similarity
            scores = [rec['similarity_score'] for rec in recommendations]
            assert scores == sorted(scores, reverse=True)
    
    def test_similar_movies_are_recommended(self, sample_dataset):
        """
        Test that similar movies are actually recommended.
        
        Avatar and Aliens should be similar (both sci-fi action with James Cameron,
        both have aliens and space themes). Titanic should be less similar (drama/romance).
        
        Validates: Requirements 5.1, 6.1, 6.3
        """
        movies_df, credits_df = sample_dataset
        
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            credits_df.to_csv(credits_path, index=False)
            
            # Run pipeline
            df = load_datasets(movies_path, credits_path)
            df = extract_metadata(df)
            df = build_tags_column(df)
            
            vectorizer = create_vectorizer(max_features=100)
            vectors = fit_transform_tags(df['tags'], vectorizer)
            similarity_matrix = compute_similarity_matrix(vectors)
            
            # Get recommendations for Avatar
            recommendations = recommend_movies('Avatar', similarity_matrix, df, n=4)
            rec_titles = [rec['title'] for rec in recommendations]
            
            # Aliens should be in top recommendations (similar sci-fi action)
            # The Terminator should also be similar (James Cameron, sci-fi action)
            # Titanic should be less similar (different genre)
            
            # At least one of the sci-fi movies should be recommended
            sci_fi_movies = ['Aliens', 'The Terminator', 'Inception']
            assert any(movie in rec_titles for movie in sci_fi_movies), \
                "Should recommend at least one sci-fi movie for Avatar"
    
    def test_recommendations_with_different_movies(self, sample_dataset):
        """
        Test that different movies get different recommendations.
        
        Validates: Requirements 6.1, 6.3
        """
        movies_df, credits_df = sample_dataset
        
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            credits_df.to_csv(credits_path, index=False)
            
            # Run pipeline
            df = load_datasets(movies_path, credits_path)
            df = extract_metadata(df)
            df = build_tags_column(df)
            
            vectorizer = create_vectorizer(max_features=100)
            vectors = fit_transform_tags(df['tags'], vectorizer)
            similarity_matrix = compute_similarity_matrix(vectors)
            
            # Get recommendations for different movies
            recs_avatar = recommend_movies('Avatar', similarity_matrix, df, n=3)
            recs_titanic = recommend_movies('Titanic', similarity_matrix, df, n=3)
            
            # Extract titles
            titles_avatar = [rec['title'] for rec in recs_avatar]
            titles_titanic = [rec['title'] for rec in recs_titanic]
            
            # Recommendations should be different (at least partially)
            # Avatar (sci-fi) and Titanic (drama) should have different recommendations
            assert titles_avatar != titles_titanic, \
                "Different movies should get different recommendations"
    
    def test_minimum_recommendation_count(self, sample_dataset):
        """
        Test that at least 5 recommendations are returned when available.
        
        Validates: Requirement 6.4
        """
        movies_df, credits_df = sample_dataset
        
        # Add more movies to ensure we have at least 6 total
        additional_movies = {
            'movie_id': [6, 7, 8],
            'title': ['The Matrix', 'Blade Runner', 'Star Wars'],
            'genres': [
                '[{"name": "Action"}, {"name": "Science Fiction"}]',
                '[{"name": "Science Fiction"}, {"name": "Thriller"}]',
                '[{"name": "Action"}, {"name": "Adventure"}, {"name": "Science Fiction"}]'
            ],
            'keywords': [
                '[{"name": "virtual reality"}, {"name": "hacker"}]',
                '[{"name": "dystopia"}, {"name": "android"}]',
                '[{"name": "space"}, {"name": "rebellion"}]'
            ],
            'overview': [
                'A hacker discovers reality is a simulation',
                'A detective hunts rogue androids',
                'A farm boy joins a rebellion in space'
            ]
        }
        
        additional_credits = {
            'movie_id': [6, 7, 8],
            'cast': [
                '[{"name": "Keanu Reeves"}, {"name": "Laurence Fishburne"}]',
                '[{"name": "Harrison Ford"}, {"name": "Rutger Hauer"}]',
                '[{"name": "Mark Hamill"}, {"name": "Harrison Ford"}]'
            ],
            'crew': [
                '[{"name": "Wachowski", "job": "Director"}]',
                '[{"name": "Ridley Scott", "job": "Director"}]',
                '[{"name": "George Lucas", "job": "Director"}]'
            ]
        }
        
        # Combine datasets
        movies_df = pd.concat([movies_df, pd.DataFrame(additional_movies)], ignore_index=True)
        credits_df = pd.concat([credits_df, pd.DataFrame(additional_credits)], ignore_index=True)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            credits_df.to_csv(credits_path, index=False)
            
            # Run pipeline
            df = load_datasets(movies_path, credits_path)
            df = extract_metadata(df)
            df = build_tags_column(df)
            
            vectorizer = create_vectorizer(max_features=100)
            vectors = fit_transform_tags(df['tags'], vectorizer)
            similarity_matrix = compute_similarity_matrix(vectors)
            
            # Request 5 recommendations
            recommendations = recommend_movies('Avatar', similarity_matrix, df, n=5)
            
            # Should return at least 5 recommendations (we have 8 movies total)
            assert len(recommendations) >= 5, \
                "Should return at least 5 recommendations when available"
    
    def test_error_handling_in_pipeline(self):
        """
        Test error handling throughout the pipeline.
        
        Validates: Requirement 11.1, 11.2, 11.3
        """
        # Test with missing files
        with pytest.raises(FileNotFoundError):
            load_datasets('nonexistent_movies.csv', 'nonexistent_credits.csv')
        
        # Test with invalid movie title
        df = pd.DataFrame({
            'title': ['Movie A', 'Movie B'],
            'movie_id': [1, 2]
        })
        
        similarity_matrix = np.array([
            [1.0, 0.5],
            [0.5, 1.0]
        ])
        
        with pytest.raises(ValueError) as exc_info:
            recommend_movies('NonExistent Movie', similarity_matrix, df, n=5)
        
        assert 'not found' in str(exc_info.value)


class TestPosterIntegration:
    """Integration tests for poster service."""
    
    def test_poster_retrieval_with_placeholder_fallback(self):
        """
        Test poster retrieval with fallback to placeholder.
        
        Validates: Requirements 8.3, 9.2, 9.3
        """
        # Test placeholder (doesn't require API key)
        placeholder_url = get_placeholder_image()
        assert placeholder_url is not None
        assert placeholder_url.startswith('http')
        
        # Test with API key provided (mock scenario)
        # Note: Actual API test would require valid API key
        # This test verifies the function signature and error handling
        try:
            poster_url = get_tmdb_poster_url(999999999, api_key="test_key")
            # If it returns, should be None or valid URL
            if poster_url is not None:
                assert poster_url.startswith('http')
        except ValueError:
            # Expected if no API key is available
            pass
    
    def test_poster_url_format(self):
        """
        Test that poster URLs have correct format.
        
        Validates: Requirement 9.1
        """
        # Get placeholder (always available)
        placeholder_url = get_placeholder_image()
        
        # Verify URL format
        assert isinstance(placeholder_url, str)
        assert len(placeholder_url) > 0
        assert placeholder_url.startswith('http')


class TestDataPersistence:
    """Integration tests for data persistence."""
    
    def test_save_and_load_processed_data(self, tmp_path):
        """
        Test saving and loading processed data.
        
        This validates that the data preparation script can save processed
        data and the application can load it.
        
        Validates: Requirements 1.1, 1.2
        """
        # Create sample processed data
        df = pd.DataFrame({
            'movie_id': [1, 2, 3],
            'title': ['Movie A', 'Movie B', 'Movie C'],
            'tags': ['action adventure', 'comedy romance', 'thriller drama']
        })
        
        similarity_matrix = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.6],
            [0.3, 0.6, 1.0]
        ])
        
        # Save to temporary directory
        output_dir = tmp_path / "processed"
        output_dir.mkdir()
        
        df_path = output_dir / "movies_processed.pkl"
        sim_path = output_dir / "similarity_matrix.pkl"
        
        df.to_pickle(df_path)
        
        import pickle
        with open(sim_path, "wb") as f:
            pickle.dump(similarity_matrix, f)
        
        # Load back
        loaded_df = pd.read_pickle(df_path)
        
        with open(sim_path, "rb") as f:
            loaded_sim = pickle.load(f)
        
        # Verify data integrity
        assert len(loaded_df) == 3
        assert loaded_df['title'].tolist() == ['Movie A', 'Movie B', 'Movie C']
        assert np.array_equal(loaded_sim, similarity_matrix)


class TestPerformance:
    """Integration tests for performance requirements."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        # Create sample movies data
        movies_data = {
            'movie_id': [1, 2, 3, 4, 5],
            'title': ['Avatar', 'Aliens', 'Titanic', 'The Terminator', 'Inception'],
            'genres': [
                '[{"name": "Action"}, {"name": "Adventure"}, {"name": "Science Fiction"}]',
                '[{"name": "Action"}, {"name": "Science Fiction"}, {"name": "Thriller"}]',
                '[{"name": "Drama"}, {"name": "Romance"}]',
                '[{"name": "Action"}, {"name": "Science Fiction"}]',
                '[{"name": "Action"}, {"name": "Science Fiction"}, {"name": "Thriller"}]'
            ],
            'keywords': [
                '[{"name": "future"}, {"name": "alien"}, {"name": "space"}]',
                '[{"name": "alien"}, {"name": "space"}, {"name": "monster"}]',
                '[{"name": "ship"}, {"name": "ocean"}, {"name": "disaster"}]',
                '[{"name": "cyborg"}, {"name": "future"}, {"name": "time travel"}]',
                '[{"name": "dream"}, {"name": "subconscious"}, {"name": "heist"}]'
            ],
            'overview': [
                'A marine on an alien planet discovers a new world',
                'Crew of a spaceship encounters deadly alien creatures',
                'A ship sinks in the Atlantic Ocean',
                'A cyborg assassin travels back in time',
                'A thief enters dreams to steal secrets'
            ]
        }
        
        # Create sample credits data
        credits_data = {
            'movie_id': [1, 2, 3, 4, 5],
            'cast': [
                '[{"name": "Sam Worthington"}, {"name": "Zoe Saldana"}, {"name": "Sigourney Weaver"}]',
                '[{"name": "Sigourney Weaver"}, {"name": "Michael Biehn"}, {"name": "Lance Henriksen"}]',
                '[{"name": "Leonardo DiCaprio"}, {"name": "Kate Winslet"}, {"name": "Billy Zane"}]',
                '[{"name": "Arnold Schwarzenegger"}, {"name": "Linda Hamilton"}, {"name": "Michael Biehn"}]',
                '[{"name": "Leonardo DiCaprio"}, {"name": "Joseph Gordon Levitt"}, {"name": "Ellen Page"}]'
            ],
            'crew': [
                '[{"name": "James Cameron", "job": "Director"}, {"name": "Jon Landau", "job": "Producer"}]',
                '[{"name": "James Cameron", "job": "Director"}, {"name": "Gale Anne Hurd", "job": "Producer"}]',
                '[{"name": "James Cameron", "job": "Director"}, {"name": "Jon Landau", "job": "Producer"}]',
                '[{"name": "James Cameron", "job": "Director"}, {"name": "Gale Anne Hurd", "job": "Producer"}]',
                '[{"name": "Christopher Nolan", "job": "Director"}, {"name": "Emma Thomas", "job": "Producer"}]'
            ]
        }
        
        return pd.DataFrame(movies_data), pd.DataFrame(credits_data)
    
    def test_recommendation_generation_is_fast(self, sample_dataset):
        """
        Test that recommendations are generated quickly.
        
        Validates: Requirement 12.1, 12.2
        """
        import time
        
        movies_df, credits_df = sample_dataset
        
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            credits_df.to_csv(credits_path, index=False)
            
            # Run pipeline
            df = load_datasets(movies_path, credits_path)
            df = extract_metadata(df)
            df = build_tags_column(df)
            
            vectorizer = create_vectorizer(max_features=100)
            vectors = fit_transform_tags(df['tags'], vectorizer)
            similarity_matrix = compute_similarity_matrix(vectors)
            
            # Time recommendation generation
            start_time = time.time()
            recommendations = recommend_movies('Avatar', similarity_matrix, df, n=5)
            end_time = time.time()
            
            elapsed_time = end_time - start_time
            
            # Should be very fast with precomputed similarity matrix
            # (less than 0.1 seconds for small dataset)
            assert elapsed_time < 1.0, \
                f"Recommendation generation took {elapsed_time:.3f}s, should be < 1.0s"
            
            # Verify we got results
            assert len(recommendations) > 0


class TestRobustness:
    """Integration tests for system robustness."""
    
    def test_handles_empty_metadata_gracefully(self):
        """
        Test that system handles movies with empty metadata.
        
        Validates: Requirements 2.6, 11.1
        """
        # Create dataset with empty metadata
        movies_data = {
            'movie_id': [1, 2],
            'title': ['Movie A', 'Movie B'],
            'genres': ['[]', '[{"name": "Action"}]'],
            'keywords': ['[]', '[{"name": "keyword"}]'],
            'overview': ['', 'An overview']
        }
        
        credits_data = {
            'movie_id': [1, 2],
            'cast': ['[]', '[{"name": "Actor"}]'],
            'crew': ['[]', '[{"name": "Director", "job": "Director"}]']
        }
        
        movies_df = pd.DataFrame(movies_data)
        credits_df = pd.DataFrame(credits_data)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            credits_df.to_csv(credits_path, index=False)
            
            # Should not raise exceptions
            df = load_datasets(movies_path, credits_path)
            df = extract_metadata(df)
            df = build_tags_column(df)
            
            # Verify empty metadata is handled
            assert df.iloc[0]['genres'] == []
            assert df.iloc[0]['keywords'] == []
            assert df.iloc[0]['cast'] == []
            assert df.iloc[0]['director'] == ''
            
            # Should still be able to create tags (even if empty)
            assert 'tags' in df.columns
            assert isinstance(df.iloc[0]['tags'], str)
    
    def test_handles_malformed_json_gracefully(self):
        """
        Test that system handles malformed JSON in metadata.
        
        Validates: Requirements 2.6, 11.1
        """
        # Create dataset with malformed JSON
        movies_data = {
            'movie_id': [1, 2],
            'title': ['Movie A', 'Movie B'],
            'genres': ['[{"name": "Action"', '[{"name": "Drama"}]'],  # Malformed
            'keywords': ['not json at all', '[{"name": "keyword"}]'],
            'overview': ['Overview', 'Another overview']
        }
        
        credits_data = {
            'movie_id': [1, 2],
            'cast': ['{name: "Actor"}', '[{"name": "Actor"}]'],  # Invalid JSON
            'crew': ['[{"name": "Director"', '[{"name": "Director", "job": "Director"}]']
        }
        
        movies_df = pd.DataFrame(movies_data)
        credits_df = pd.DataFrame(credits_data)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            credits_df.to_csv(credits_path, index=False)
            
            # Should not raise exceptions
            df = load_datasets(movies_path, credits_path)
            df = extract_metadata(df)
            df = build_tags_column(df)
            
            # Malformed JSON should be handled as empty
            assert df.iloc[0]['genres'] == []
            assert df.iloc[0]['keywords'] == []
            assert df.iloc[0]['cast'] == []
            
            # Valid data should still be processed
            assert df.iloc[1]['genres'] == ['Drama']
            assert df.iloc[1]['keywords'] == ['keyword']
