"""
Unit tests for data processor module.

This module contains unit tests for the data loading and merging functionality,
focusing on specific examples and edge cases.
"""

import pandas as pd
import pytest
import tempfile
import os
from src.data_processor import load_datasets


class TestLoadDatasets:
    """Unit tests for load_datasets function."""
    
    def test_load_valid_files(self):
        """
        Test loading with valid files.
        
        Validates: Requirements 1.1
        
        Verifies that load_datasets successfully loads and merges two valid
        CSV files containing movies and credits data.
        """
        # Create sample movies data
        movies_data = {
            'movie_id': [1, 2, 3],
            'title': ['Avatar', 'Titanic', 'Inception'],
            'genres': ['[{"name": "Action"}]', '[{"name": "Drama"}]', '[{"name": "Sci-Fi"}]'],
            'overview': ['A marine on an alien planet', 'A ship sinks', 'Dreams within dreams']
        }
        movies_df = pd.DataFrame(movies_data)
        
        # Create sample credits data
        credits_data = {
            'movie_id': [1, 2, 3],
            'cast': ['[{"name": "Sam Worthington"}]', '[{"name": "Leonardo DiCaprio"}]', '[{"name": "Leonardo DiCaprio"}]'],
            'crew': ['[{"name": "James Cameron", "job": "Director"}]', '[{"name": "James Cameron", "job": "Director"}]', '[{"name": "Christopher Nolan", "job": "Director"}]']
        }
        credits_df = pd.DataFrame(credits_data)
        
        # Write to temporary CSV files
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            credits_df.to_csv(credits_path, index=False)
            
            # Load and merge datasets
            result_df = load_datasets(movies_path, credits_path)
            
            # Verify the result
            assert len(result_df) == 3, "Should have 3 merged records"
            assert 'movie_id' in result_df.columns, "Should have movie_id column"
            assert 'title' in result_df.columns, "Should have title column from movies"
            assert 'cast' in result_df.columns, "Should have cast column from credits"
            assert 'crew' in result_df.columns, "Should have crew column from credits"
            
            # Verify data integrity
            assert result_df[result_df['movie_id'] == 1]['title'].iloc[0] == 'Avatar'
            assert result_df[result_df['movie_id'] == 2]['title'].iloc[0] == 'Titanic'
            assert result_df[result_df['movie_id'] == 3]['title'].iloc[0] == 'Inception'
    
    def test_missing_movies_file(self):
        """
        Test error handling for missing movies file.
        
        Validates: Requirements 1.3
        
        Verifies that load_datasets raises FileNotFoundError with a descriptive
        message when the movies CSV file is missing.
        """
        # Create only credits file
        credits_data = {
            'movie_id': [1, 2],
            'cast': ['[{"name": "Actor 1"}]', '[{"name": "Actor 2"}]'],
            'crew': ['[{"name": "Director 1"}]', '[{"name": "Director 2"}]']
        }
        credits_df = pd.DataFrame(credits_data)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'nonexistent_movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            credits_df.to_csv(credits_path, index=False)
            
            # Verify FileNotFoundError is raised
            with pytest.raises(FileNotFoundError) as exc_info:
                load_datasets(movies_path, credits_path)
            
            # Verify error message is descriptive
            assert 'Movies dataset file not found' in str(exc_info.value)
            assert movies_path in str(exc_info.value)
    
    def test_missing_credits_file(self):
        """
        Test error handling for missing credits file.
        
        Validates: Requirements 1.3
        
        Verifies that load_datasets raises FileNotFoundError with a descriptive
        message when the credits CSV file is missing.
        """
        # Create only movies file
        movies_data = {
            'movie_id': [1, 2],
            'title': ['Movie 1', 'Movie 2'],
            'genres': ['[{"name": "Action"}]', '[{"name": "Drama"}]'],
            'overview': ['Overview 1', 'Overview 2']
        }
        movies_df = pd.DataFrame(movies_data)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'nonexistent_credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            
            # Verify FileNotFoundError is raised
            with pytest.raises(FileNotFoundError) as exc_info:
                load_datasets(movies_path, credits_path)
            
            # Verify error message is descriptive
            assert 'Credits dataset file not found' in str(exc_info.value)
            assert credits_path in str(exc_info.value)
    
    def test_missing_movie_id_column_in_movies(self):
        """
        Test error handling when movie_id column is missing from movies dataset.
        
        Validates: Requirements 1.3
        
        Verifies that load_datasets raises ValueError when the movies dataset
        is missing the required movie_id column.
        """
        # Create movies data without movie_id column
        movies_data = {
            'title': ['Movie 1', 'Movie 2'],
            'genres': ['[{"name": "Action"}]', '[{"name": "Drama"}]'],
            'overview': ['Overview 1', 'Overview 2']
        }
        movies_df = pd.DataFrame(movies_data)
        
        # Create valid credits data
        credits_data = {
            'movie_id': [1, 2],
            'cast': ['[{"name": "Actor 1"}]', '[{"name": "Actor 2"}]'],
            'crew': ['[{"name": "Director 1"}]', '[{"name": "Director 2"}]']
        }
        credits_df = pd.DataFrame(credits_data)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            credits_df.to_csv(credits_path, index=False)
            
            # Verify ValueError is raised
            with pytest.raises(ValueError) as exc_info:
                load_datasets(movies_path, credits_path)
            
            # Verify error message is descriptive
            assert "missing required 'movie_id' column" in str(exc_info.value)
    
    def test_missing_movie_id_column_in_credits(self):
        """
        Test error handling when movie_id column is missing from credits dataset.
        
        Validates: Requirements 1.3
        
        Verifies that load_datasets raises ValueError when the credits dataset
        is missing the required movie_id column.
        """
        # Create valid movies data
        movies_data = {
            'movie_id': [1, 2],
            'title': ['Movie 1', 'Movie 2'],
            'genres': ['[{"name": "Action"}]', '[{"name": "Drama"}]'],
            'overview': ['Overview 1', 'Overview 2']
        }
        movies_df = pd.DataFrame(movies_data)
        
        # Create credits data without movie_id column
        credits_data = {
            'cast': ['[{"name": "Actor 1"}]', '[{"name": "Actor 2"}]'],
            'crew': ['[{"name": "Director 1"}]', '[{"name": "Director 2"}]']
        }
        credits_df = pd.DataFrame(credits_data)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            movies_path = os.path.join(tmpdir, 'movies.csv')
            credits_path = os.path.join(tmpdir, 'credits.csv')
            
            movies_df.to_csv(movies_path, index=False)
            credits_df.to_csv(credits_path, index=False)
            
            # Verify ValueError is raised
            with pytest.raises(ValueError) as exc_info:
                load_datasets(movies_path, credits_path)
            
            # Verify error message is descriptive
            assert "missing required 'movie_id' column" in str(exc_info.value)


class TestMetadataExtraction:
    """Unit tests for metadata extraction functions."""
    
    def test_safe_parse_json_with_valid_data(self):
        """
        Test JSON parsing with valid data.
        
        Validates: Requirements 2.6
        
        Verifies that safe_parse_json correctly parses valid JSON strings
        and returns the expected data structures.
        """
        from src.data_processor import safe_parse_json
        
        # Test parsing valid JSON array
        json_str = '[{"name": "Action"}, {"name": "Adventure"}]'
        result = safe_parse_json(json_str, [])
        assert result == [{"name": "Action"}, {"name": "Adventure"}]
        
        # Test parsing valid JSON object
        json_str = '{"name": "James Cameron", "job": "Director"}'
        result = safe_parse_json(json_str, {})
        assert result == {"name": "James Cameron", "job": "Director"}
        
        # Test parsing empty array
        json_str = '[]'
        result = safe_parse_json(json_str, [])
        assert result == []
    
    def test_safe_parse_json_with_malformed_json(self):
        """
        Test handling of malformed JSON (edge case).
        
        Validates: Requirements 2.6
        
        Verifies that safe_parse_json gracefully handles malformed JSON
        by returning the default value without raising exceptions.
        """
        from src.data_processor import safe_parse_json
        
        # Test with malformed JSON (missing closing bracket)
        malformed_json = '[{"name": "Action"'
        result = safe_parse_json(malformed_json, [])
        assert result == [], "Should return default value for malformed JSON"
        
        # Test with invalid JSON syntax
        malformed_json = '{name: "Action"}'  # Missing quotes around key
        result = safe_parse_json(malformed_json, [])
        assert result == [], "Should return default value for invalid JSON syntax"
        
        # Test with non-JSON string
        malformed_json = 'not a json string'
        result = safe_parse_json(malformed_json, {})
        assert result == {}, "Should return default value for non-JSON string"
    
    def test_safe_parse_json_with_null_values(self):
        """
        Test handling of null values (edge case).
        
        Validates: Requirements 2.6
        
        Verifies that safe_parse_json gracefully handles null/None values
        by returning the default value without raising exceptions.
        """
        from src.data_processor import safe_parse_json
        
        # Test with None value
        result = safe_parse_json(None, [])
        assert result == [], "Should return default value for None"
        
        # Test with pd.NA (pandas null)
        result = safe_parse_json(pd.NA, [])
        assert result == [], "Should return default value for pd.NA"
        
        # Test with empty string
        result = safe_parse_json('', [])
        assert result == [], "Should return default value for empty string"
    
    def test_get_top_cast_with_valid_data(self):
        """
        Test cast extraction with valid data.
        
        Validates: Requirements 2.6
        
        Verifies that get_top_cast correctly extracts cast member names
        from valid JSON data.
        """
        from src.data_processor import get_top_cast
        
        # Test extracting top 3 cast members
        cast_json = '[{"name": "Sam Worthington"}, {"name": "Zoe Saldana"}, {"name": "Sigourney Weaver"}, {"name": "Stephen Lang"}]'
        result = get_top_cast(cast_json, 3)
        assert result == ["Sam Worthington", "Zoe Saldana", "Sigourney Weaver"]
        
        # Test with fewer than requested cast members
        cast_json = '[{"name": "Actor 1"}, {"name": "Actor 2"}]'
        result = get_top_cast(cast_json, 3)
        assert result == ["Actor 1", "Actor 2"]
    
    def test_get_top_cast_with_malformed_json(self):
        """
        Test cast extraction with malformed JSON (edge case).
        
        Validates: Requirements 2.6
        
        Verifies that get_top_cast gracefully handles malformed JSON
        by returning an empty list.
        """
        from src.data_processor import get_top_cast
        
        # Test with malformed JSON
        malformed_json = '[{"name": "Actor"'
        result = get_top_cast(malformed_json, 3)
        assert result == [], "Should return empty list for malformed JSON"
        
        # Test with non-list JSON
        non_list_json = '{"name": "Actor"}'
        result = get_top_cast(non_list_json, 3)
        assert result == [], "Should return empty list for non-list JSON"
    
    def test_get_top_cast_with_null_values(self):
        """
        Test cast extraction with null values (edge case).
        
        Validates: Requirements 2.6
        
        Verifies that get_top_cast gracefully handles null values
        by returning an empty list.
        """
        from src.data_processor import get_top_cast
        
        # Test with None value
        result = get_top_cast(None, 3)
        assert result == [], "Should return empty list for None"
        
        # Test with empty string
        result = get_top_cast('', 3)
        assert result == [], "Should return empty list for empty string"
    
    def test_get_director_with_valid_data(self):
        """
        Test director extraction with valid data.
        
        Validates: Requirements 2.6
        
        Verifies that get_director correctly extracts the director name
        from valid crew JSON data.
        """
        from src.data_processor import get_director
        
        # Test extracting director from crew
        crew_json = '[{"name": "James Cameron", "job": "Director"}, {"name": "Jon Landau", "job": "Producer"}]'
        result = get_director(crew_json)
        assert result == "James Cameron"
        
        # Test with director not first in list
        crew_json = '[{"name": "Jon Landau", "job": "Producer"}, {"name": "James Cameron", "job": "Director"}]'
        result = get_director(crew_json)
        assert result == "James Cameron"
    
    def test_get_director_with_malformed_json(self):
        """
        Test director extraction with malformed JSON (edge case).
        
        Validates: Requirements 2.6
        
        Verifies that get_director gracefully handles malformed JSON
        by returning an empty string.
        """
        from src.data_processor import get_director
        
        # Test with malformed JSON
        malformed_json = '[{"name": "Director"'
        result = get_director(malformed_json)
        assert result == '', "Should return empty string for malformed JSON"
        
        # Test with non-list JSON
        non_list_json = '{"name": "Director", "job": "Director"}'
        result = get_director(non_list_json)
        assert result == '', "Should return empty string for non-list JSON"
    
    def test_get_director_with_null_values(self):
        """
        Test director extraction with null values (edge case).
        
        Validates: Requirements 2.6
        
        Verifies that get_director gracefully handles null values
        by returning an empty string.
        """
        from src.data_processor import get_director
        
        # Test with None value
        result = get_director(None)
        assert result == '', "Should return empty string for None"
        
        # Test with empty string
        result = get_director('')
        assert result == '', "Should return empty string for empty string"
        
        # Test with no director in crew
        crew_json = '[{"name": "Jon Landau", "job": "Producer"}]'
        result = get_director(crew_json)
        assert result == '', "Should return empty string when no director found"
    
    def test_extract_metadata_with_valid_data(self):
        """
        Test metadata extraction with valid data.
        
        Validates: Requirements 2.6
        
        Verifies that extract_metadata correctly processes all metadata fields
        from a valid dataset.
        """
        from src.data_processor import extract_metadata
        
        # Create sample merged data
        data = {
            'movie_id': [1, 2],
            'title': ['Avatar', 'Titanic'],
            'genres': ['[{"name": "Action"}, {"name": "Adventure"}]', '[{"name": "Drama"}, {"name": "Romance"}]'],
            'keywords': ['[{"name": "future"}, {"name": "alien"}]', '[{"name": "ship"}, {"name": "iceberg"}]'],
            'cast': ['[{"name": "Sam Worthington"}, {"name": "Zoe Saldana"}, {"name": "Sigourney Weaver"}]', 
                     '[{"name": "Leonardo DiCaprio"}, {"name": "Kate Winslet"}]'],
            'crew': ['[{"name": "James Cameron", "job": "Director"}]', '[{"name": "James Cameron", "job": "Director"}]'],
            'overview': ['A marine on an alien planet', 'A ship sinks']
        }
        df = pd.DataFrame(data)
        
        # Extract metadata
        result_df = extract_metadata(df)
        
        # Verify structure
        assert len(result_df) == 2
        assert 'movie_id' in result_df.columns
        assert 'title' in result_df.columns
        assert 'genres' in result_df.columns
        assert 'keywords' in result_df.columns
        assert 'cast' in result_df.columns
        assert 'director' in result_df.columns
        assert 'overview' in result_df.columns
        
        # Verify data extraction
        assert result_df.iloc[0]['genres'] == ['Action', 'Adventure']
        assert result_df.iloc[0]['keywords'] == ['future', 'alien']
        assert result_df.iloc[0]['cast'] == ['Sam Worthington', 'Zoe Saldana', 'Sigourney Weaver']
        assert result_df.iloc[0]['director'] == 'James Cameron'
        assert result_df.iloc[0]['overview'] == 'A marine on an alien planet'
    
    def test_extract_metadata_with_null_values(self):
        """
        Test metadata extraction with null values (edge case).
        
        Validates: Requirements 2.6
        
        Verifies that extract_metadata gracefully handles null/missing values
        in metadata fields without system failure.
        """
        from src.data_processor import extract_metadata
        
        # Create sample data with null values
        data = {
            'movie_id': [1, 2],
            'title': ['Movie 1', 'Movie 2'],
            'genres': [None, '[{"name": "Action"}]'],
            'keywords': ['', '[{"name": "keyword"}]'],
            'cast': [None, '[{"name": "Actor"}]'],
            'crew': ['', '[{"name": "Director", "job": "Director"}]'],
            'overview': [None, 'An overview']
        }
        df = pd.DataFrame(data)
        
        # Extract metadata - should not raise exceptions
        result_df = extract_metadata(df)
        
        # Verify null handling
        assert result_df.iloc[0]['genres'] == []
        assert result_df.iloc[0]['keywords'] == []
        assert result_df.iloc[0]['cast'] == []
        assert result_df.iloc[0]['director'] == ''
        assert result_df.iloc[0]['overview'] == ''
        
        # Verify valid data is still processed correctly
        assert result_df.iloc[1]['genres'] == ['Action']
        assert result_df.iloc[1]['keywords'] == ['keyword']
        assert result_df.iloc[1]['cast'] == ['Actor']
        assert result_df.iloc[1]['director'] == 'Director'
        assert result_df.iloc[1]['overview'] == 'An overview'


class TestTagCreation:
    """Unit tests for tag creation and normalization functions."""
    
    def test_tag_creation_with_complete_metadata(self):
        """
        Test tag creation with complete metadata.
        
        Validates: Requirements 3.1, 3.2, 3.3
        
        Verifies that create_tags correctly combines all metadata fields
        (genres, keywords, cast, director, overview) into a single normalized
        tags string with spaces removed from names and all text lowercased.
        """
        from src.data_processor import create_tags
        
        # Create a row with complete metadata
        row = pd.Series({
            'genres': ['Action', 'Adventure', 'Science Fiction'],
            'keywords': ['future', 'space travel', 'alien'],
            'cast': ['Sam Worthington', 'Zoe Saldana', 'Sigourney Weaver'],
            'director': 'James Cameron',
            'overview': 'A marine on an alien planet discovers a new world'
        })
        
        # Create tags
        result = create_tags(row)
        
        # Verify all components are present
        assert 'action' in result, "Should contain genre 'action'"
        assert 'adventure' in result, "Should contain genre 'adventure'"
        assert 'sciencefiction' in result, "Should contain genre 'sciencefiction' with spaces removed"
        assert 'future' in result, "Should contain keyword 'future'"
        assert 'spacetravel' in result, "Should contain keyword 'spacetravel' with spaces removed"
        assert 'alien' in result, "Should contain keyword 'alien'"
        assert 'samworthington' in result, "Should contain cast 'samworthington' with spaces removed"
        assert 'zoesaldana' in result, "Should contain cast 'zoesaldana' with spaces removed"
        assert 'sigourneyweaver' in result, "Should contain cast 'sigourneyweaver' with spaces removed"
        assert 'jamescameron' in result, "Should contain director 'jamescameron' with spaces removed"
        assert 'marine' in result, "Should contain overview text"
        
        # Verify all text is lowercase
        assert result == result.lower(), "All text should be lowercase"
        
        # Verify no uppercase letters remain
        assert not any(c.isupper() for c in result), "Should not contain any uppercase letters"
    
    def test_space_removal_in_names(self):
        """
        Test space removal in multi-word names.
        
        Validates: Requirements 3.2
        
        Verifies that multi-word names have spaces removed to create single tokens.
        Example: "Sam Worthington" → "samworthington"
        """
        from src.data_processor import remove_spaces_in_names
        
        # Test with cast names
        cast_names = ["Sam Worthington", "Zoe Saldana", "Stephen Lang"]
        result = remove_spaces_in_names(cast_names)
        
        assert result == ["SamWorthington", "ZoeSaldana", "StephenLang"]
        assert "Sam Worthington" not in result, "Should not contain spaces"
        assert "SamWorthington" in result, "Should have spaces removed"
        
        # Test with genre names
        genres = ["Science Fiction", "Action", "Adventure"]
        result = remove_spaces_in_names(genres)
        
        assert result == ["ScienceFiction", "Action", "Adventure"]
        assert "Science Fiction" not in result, "Should not contain spaces"
        assert "ScienceFiction" in result, "Should have spaces removed"
        
        # Test with keywords
        keywords = ["space travel", "future", "alien planet"]
        result = remove_spaces_in_names(keywords)
        
        assert result == ["spacetravel", "future", "alienplanet"]
        assert "space travel" not in result, "Should not contain spaces"
        assert "spacetravel" in result, "Should have spaces removed"
    
    def test_empty_metadata_handling(self):
        """
        Test handling of empty metadata fields (edge case).
        
        Validates: Requirements 3.1, 3.2, 3.3
        
        Verifies that create_tags gracefully handles empty or missing metadata
        fields without raising exceptions and produces valid output.
        """
        from src.data_processor import create_tags
        
        # Test with all empty fields
        row_all_empty = pd.Series({
            'genres': [],
            'keywords': [],
            'cast': [],
            'director': '',
            'overview': ''
        })
        
        result = create_tags(row_all_empty)
        assert result == '', "Should return empty string for all empty fields"
        
        # Test with some empty fields
        row_partial = pd.Series({
            'genres': ['Action'],
            'keywords': [],
            'cast': ['Actor Name'],
            'director': '',
            'overview': ''
        })
        
        result = create_tags(row_partial)
        assert 'action' in result, "Should contain non-empty genre"
        assert 'actorname' in result, "Should contain non-empty cast"
        assert result.strip() != '', "Should not be empty when some fields have data"
        
        # Test with only overview
        row_overview_only = pd.Series({
            'genres': [],
            'keywords': [],
            'cast': [],
            'director': '',
            'overview': 'A movie about space exploration'
        })
        
        result = create_tags(row_overview_only)
        assert 'space' in result, "Should contain overview text"
        assert 'exploration' in result, "Should contain overview text"
        
        # Test with missing fields (None values)
        row_none = pd.Series({
            'genres': None,
            'keywords': None,
            'cast': None,
            'director': None,
            'overview': None
        })
        
        # Should not raise exception
        result = create_tags(row_none)
        assert isinstance(result, str), "Should return a string even with None values"
    
    def test_build_tags_column(self):
        """
        Test building tags column for entire DataFrame.
        
        Validates: Requirements 3.1, 3.4
        
        Verifies that build_tags_column correctly adds a tags column to a
        DataFrame and creates tags for all movies in the dataset.
        """
        from src.data_processor import build_tags_column
        
        # Create sample DataFrame with metadata
        data = {
            'movie_id': [1, 2, 3],
            'title': ['Avatar', 'Titanic', 'Inception'],
            'genres': [
                ['Action', 'Adventure'],
                ['Drama', 'Romance'],
                ['Science Fiction', 'Thriller']
            ],
            'keywords': [
                ['future', 'alien'],
                ['ship', 'iceberg'],
                ['dream', 'reality']
            ],
            'cast': [
                ['Sam Worthington', 'Zoe Saldana'],
                ['Leonardo DiCaprio', 'Kate Winslet'],
                ['Leonardo DiCaprio', 'Joseph Gordon Levitt']
            ],
            'director': ['James Cameron', 'James Cameron', 'Christopher Nolan'],
            'overview': [
                'A marine on an alien planet',
                'A ship sinks in the ocean',
                'Dreams within dreams'
            ]
        }
        df = pd.DataFrame(data)
        
        # Build tags column
        result_df = build_tags_column(df)
        
        # Verify tags column exists
        assert 'tags' in result_df.columns, "Should have tags column"
        
        # Verify all rows have tags
        assert len(result_df['tags']) == 3, "Should have tags for all 3 movies"
        assert all(isinstance(tag, str) for tag in result_df['tags']), "All tags should be strings"
        
        # Verify tags content for first movie
        tags_0 = result_df.iloc[0]['tags']
        assert 'action' in tags_0, "Should contain genre"
        assert 'samworthington' in tags_0, "Should contain cast with spaces removed"
        assert 'jamescameron' in tags_0, "Should contain director with spaces removed"
        assert 'marine' in tags_0, "Should contain overview text"
        
        # Verify tags content for third movie
        tags_2 = result_df.iloc[2]['tags']
        assert 'sciencefiction' in tags_2, "Should contain genre with spaces removed"
        assert 'christophernolan' in tags_2, "Should contain director with spaces removed"
        assert 'josephgordonlevitt' in tags_2, "Should contain cast with spaces removed"
        
        # Verify all tags are lowercase
        assert all(tag == tag.lower() for tag in result_df['tags']), "All tags should be lowercase"
