"""
Property-based tests for data processor module.

This module contains property-based tests using Hypothesis to validate
universal correctness properties of the data processing pipeline.
"""

import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
import tempfile
import os
from src.data_processor import load_datasets


# Feature: movie-recommendation-system, Property 1: Dataset merge preserves records
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=1, max_value=50),
    num_credits=st.integers(min_value=1, max_value=50),
    overlap_ratio=st.floats(min_value=0.1, max_value=1.0)
)
def test_property_dataset_merge_preserves_records(num_movies, num_credits, overlap_ratio):
    """
    Property 1: Dataset Merge Preserves Records
    
    **Validates: Requirements 1.2, 1.4**
    
    For any two valid datasets with matching movie IDs, merging them should 
    preserve all records from both datasets without data loss.
    
    This test verifies that:
    1. All matching movie_ids from both datasets appear in the merged result
    2. No records are lost during the merge operation
    3. The merge correctly combines data from both sources
    """
    # Generate movie IDs for both datasets with controlled overlap
    num_overlap = max(1, int(min(num_movies, num_credits) * overlap_ratio))
    
    # Create overlapping movie IDs
    overlap_ids = list(range(1, num_overlap + 1))
    movies_only_ids = list(range(num_overlap + 1, num_overlap + num_movies - num_overlap + 1))
    credits_only_ids = list(range(num_overlap + num_movies - num_overlap + 1, 
                                   num_overlap + num_movies - num_overlap + num_credits - num_overlap + 1))
    
    movies_ids = overlap_ids + movies_only_ids
    credits_ids = overlap_ids + credits_only_ids
    
    # Create movies dataset
    movies_data = {
        'movie_id': movies_ids,
        'title': [f'Movie_{i}' for i in movies_ids],
        'genres': [f'Genre_{i}' for i in movies_ids],
        'overview': [f'Overview_{i}' for i in movies_ids]
    }
    movies_df = pd.DataFrame(movies_data)
    
    # Create credits dataset
    credits_data = {
        'movie_id': credits_ids,
        'cast': [f'Cast_{i}' for i in credits_ids],
        'crew': [f'Crew_{i}' for i in credits_ids]
    }
    credits_df = pd.DataFrame(credits_data)
    
    # Write to temporary CSV files
    with tempfile.TemporaryDirectory() as tmpdir:
        movies_path = os.path.join(tmpdir, 'movies.csv')
        credits_path = os.path.join(tmpdir, 'credits.csv')
        
        movies_df.to_csv(movies_path, index=False)
        credits_df.to_csv(credits_path, index=False)
        
        # Load and merge datasets
        merged_df = load_datasets(movies_path, credits_path)
        
        # Property verification: All overlapping records should be preserved
        expected_movie_ids = set(overlap_ids)
        actual_movie_ids = set(merged_df['movie_id'].tolist())
        
        # Verify that all overlapping movie IDs are present in the merged result
        assert expected_movie_ids == actual_movie_ids, (
            f"Merge did not preserve all overlapping records. "
            f"Expected {len(expected_movie_ids)} records, got {len(actual_movie_ids)}. "
            f"Missing: {expected_movie_ids - actual_movie_ids}, "
            f"Extra: {actual_movie_ids - expected_movie_ids}"
        )
        
        # Verify that merged dataset contains columns from both sources
        assert 'title' in merged_df.columns, "Movies columns not preserved in merge"
        assert 'cast' in merged_df.columns, "Credits columns not preserved in merge"
        
        # Verify no duplicate records after merge
        assert len(merged_df) == len(merged_df['movie_id'].unique()), (
            "Merge created duplicate records"
        )
        
        # Verify data integrity: check that data from both sources is present
        for movie_id in overlap_ids:
            movie_row = merged_df[merged_df['movie_id'] == movie_id]
            assert len(movie_row) == 1, f"Movie ID {movie_id} appears multiple times"
            assert movie_row['title'].iloc[0] == f'Movie_{movie_id}', (
                f"Movie data not preserved for ID {movie_id}"
            )
            assert movie_row['cast'].iloc[0] == f'Cast_{movie_id}', (
                f"Credits data not preserved for ID {movie_id}"
            )


# Feature: movie-recommendation-system, Property 2: Complete metadata extraction
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=1, max_value=20),
    has_genres=st.booleans(),
    has_keywords=st.booleans(),
    has_cast=st.booleans(),
    has_crew=st.booleans(),
    has_overview=st.booleans()
)
def test_property_complete_metadata_extraction(num_movies, has_genres, has_keywords, has_cast, has_crew, has_overview):
    """
    Property 2: Complete Metadata Extraction
    
    **Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5**
    
    For any valid movie record with metadata fields, processing should extract 
    all required fields (genres, keywords, top 3 cast, director, overview) and 
    populate them in the output.
    
    This test verifies that:
    1. All required metadata fields are present in the output
    2. Genres are extracted when present
    3. Keywords are extracted when present
    4. Top 3 cast members are extracted when present
    5. Director is extracted from crew when present
    6. Overview is extracted when present
    """
    from src.data_processor import extract_metadata
    import json
    
    # Generate test data with controlled metadata presence
    data = {
        'movie_id': list(range(1, num_movies + 1)),
        'title': [f'Movie_{i}' for i in range(1, num_movies + 1)]
    }
    
    # Add genres if flag is set
    if has_genres:
        data['genres'] = [
            json.dumps([{'name': f'Genre{j}'} for j in range(1, (i % 3) + 2)])
            for i in range(1, num_movies + 1)
        ]
    
    # Add keywords if flag is set
    if has_keywords:
        data['keywords'] = [
            json.dumps([{'name': f'Keyword{j}'} for j in range(1, ((i % 3) + 1) + 1)])
            for i in range(1, num_movies + 1)
        ]
    
    # Add cast if flag is set
    if has_cast:
        data['cast'] = [
            json.dumps([{'name': f'Actor{j}_{i}'} for j in range(1, 5)])
            for i in range(1, num_movies + 1)
        ]
    
    # Add crew if flag is set
    if has_crew:
        data['crew'] = [
            json.dumps([
                {'name': f'Director_{i}', 'job': 'Director'},
                {'name': f'Producer_{i}', 'job': 'Producer'}
            ])
            for i in range(1, num_movies + 1)
        ]
    
    # Add overview if flag is set
    if has_overview:
        data['overview'] = [f'Overview text for movie {i}' for i in range(1, num_movies + 1)]
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Extract metadata
    result_df = extract_metadata(df)
    
    # Property verification: All required fields should be present
    required_fields = ['movie_id', 'title', 'genres', 'keywords', 'cast', 'director', 'overview']
    for field in required_fields:
        assert field in result_df.columns, f"Required field '{field}' missing from output"
    
    # Verify correct number of records
    assert len(result_df) == num_movies, (
        f"Expected {num_movies} records, got {len(result_df)}"
    )
    
    # Verify each record has all metadata fields populated
    for idx, row in result_df.iterrows():
        # Genres should be a list
        assert isinstance(row['genres'], list), f"Genres should be a list for movie_id {row['movie_id']}"
        if has_genres:
            assert len(row['genres']) > 0, f"Genres should be extracted for movie_id {row['movie_id']}"
        
        # Keywords should be a list
        assert isinstance(row['keywords'], list), f"Keywords should be a list for movie_id {row['movie_id']}"
        if has_keywords:
            assert len(row['keywords']) > 0, f"Keywords should be extracted for movie_id {row['movie_id']}"
        
        # Cast should be a list with at most 3 members
        assert isinstance(row['cast'], list), f"Cast should be a list for movie_id {row['movie_id']}"
        if has_cast:
            assert len(row['cast']) > 0, f"Cast should be extracted for movie_id {row['movie_id']}"
            assert len(row['cast']) <= 3, f"Cast should have at most 3 members for movie_id {row['movie_id']}"
        
        # Director should be a string
        assert isinstance(row['director'], str), f"Director should be a string for movie_id {row['movie_id']}"
        if has_crew:
            assert row['director'] != '', f"Director should be extracted for movie_id {row['movie_id']}"
        
        # Overview should be a string
        assert isinstance(row['overview'], str), f"Overview should be a string for movie_id {row['movie_id']}"
        if has_overview:
            assert row['overview'] != '', f"Overview should be extracted for movie_id {row['movie_id']}"



# Feature: movie-recommendation-system, Property 3: Tag field completeness
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=1, max_value=20),
    has_genres=st.booleans(),
    has_keywords=st.booleans(),
    has_cast=st.booleans(),
    has_director=st.booleans(),
    has_overview=st.booleans()
)
def test_property_tag_field_completeness(num_movies, has_genres, has_keywords, has_cast, has_director, has_overview):
    """
    Property 3: Tag Field Completeness
    
    **Validates: Requirements 3.1**
    
    For any movie record, the generated tags field should contain elements 
    from all available metadata fields (genres, keywords, cast, director, overview).
    
    This test verifies that:
    1. Tags are created for all movies
    2. When metadata fields are present, they appear in the tags
    3. Tags combine all available metadata sources
    4. Empty metadata fields don't break tag creation
    """
    from src.data_processor import build_tags_column
    import json
    
    # Generate test data with controlled metadata presence
    data = {
        'movie_id': list(range(1, num_movies + 1)),
        'title': [f'Movie_{i}' for i in range(1, num_movies + 1)],
        'genres': [],
        'keywords': [],
        'cast': [],
        'director': [],
        'overview': []
    }
    
    # Build metadata for each movie
    for i in range(1, num_movies + 1):
        # Add genres if flag is set
        if has_genres:
            data['genres'].append([f'Genre{j}' for j in range(1, (i % 3) + 2)])
        else:
            data['genres'].append([])
        
        # Add keywords if flag is set
        if has_keywords:
            data['keywords'].append([f'Keyword{j}' for j in range(1, ((i % 3) + 1) + 1)])
        else:
            data['keywords'].append([])
        
        # Add cast if flag is set
        if has_cast:
            data['cast'].append([f'Actor {j}' for j in range(1, 4)])
        else:
            data['cast'].append([])
        
        # Add director if flag is set
        if has_director:
            data['director'].append(f'Director {i}')
        else:
            data['director'].append('')
        
        # Add overview if flag is set
        if has_overview:
            data['overview'].append(f'This is an overview for movie {i}')
        else:
            data['overview'].append('')
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Build tags column
    result_df = build_tags_column(df)
    
    # Property verification: Tags column should exist
    assert 'tags' in result_df.columns, "Tags column should be created"
    
    # Verify correct number of records
    assert len(result_df) == num_movies, (
        f"Expected {num_movies} records, got {len(result_df)}"
    )
    
    # Verify each record has tags field populated
    for idx, row in result_df.iterrows():
        tags = row['tags']
        
        # Tags should be a string
        assert isinstance(tags, str), f"Tags should be a string for movie_id {row['movie_id']}"
        
        # If any metadata is present, tags should not be empty
        has_any_metadata = (
            (has_genres and len(row['genres']) > 0) or
            (has_keywords and len(row['keywords']) > 0) or
            (has_cast and len(row['cast']) > 0) or
            (has_director and row['director'] != '') or
            (has_overview and row['overview'] != '')
        )
        
        if has_any_metadata:
            assert tags != '', f"Tags should not be empty when metadata is present for movie_id {row['movie_id']}"
        
        # Verify that tags contain elements from available metadata fields
        tags_lower = tags.lower()
        
        # Check genres appear in tags
        if has_genres and len(row['genres']) > 0:
            for genre in row['genres']:
                # Genre should appear without spaces and in lowercase
                genre_normalized = genre.replace(' ', '').lower()
                assert genre_normalized in tags_lower, (
                    f"Genre '{genre}' should appear in tags for movie_id {row['movie_id']}"
                )
        
        # Check keywords appear in tags
        if has_keywords and len(row['keywords']) > 0:
            for keyword in row['keywords']:
                # Keyword should appear without spaces and in lowercase
                keyword_normalized = keyword.replace(' ', '').lower()
                assert keyword_normalized in tags_lower, (
                    f"Keyword '{keyword}' should appear in tags for movie_id {row['movie_id']}"
                )
        
        # Check cast appears in tags
        if has_cast and len(row['cast']) > 0:
            for actor in row['cast']:
                # Actor name should appear without spaces and in lowercase
                actor_normalized = actor.replace(' ', '').lower()
                assert actor_normalized in tags_lower, (
                    f"Actor '{actor}' should appear in tags for movie_id {row['movie_id']}"
                )
        
        # Check director appears in tags
        if has_director and row['director'] != '':
            director_normalized = row['director'].replace(' ', '').lower()
            assert director_normalized in tags_lower, (
                f"Director '{row['director']}' should appear in tags for movie_id {row['movie_id']}"
            )
        
        # Check overview appears in tags (overview is not space-removed, just lowercased)
        if has_overview and row['overview'] != '':
            overview_normalized = row['overview'].lower()
            assert overview_normalized in tags_lower, (
                f"Overview should appear in tags for movie_id {row['movie_id']}"
            )



# Feature: movie-recommendation-system, Property 4: Text normalization consistency
@settings(max_examples=100)
@given(
    text_input=st.one_of(
        st.text(min_size=1, max_size=100),
        st.lists(st.text(min_size=1, max_size=50), min_size=1, max_size=20)
    )
)
def test_property_text_normalization_consistency(text_input):
    """
    Property 4: Text Normalization Consistency
    
    **Validates: Requirements 3.2, 3.3**
    
    For any input text containing spaces and mixed case, the normalized output 
    should have all spaces removed from multi-word tokens and all characters 
    converted to lowercase.
    
    This test verifies that:
    1. Multi-word names have spaces removed (e.g., "Sam Worthington" → "samworthington")
    2. All text is converted to lowercase
    3. Normalization is consistent across different input types
    4. The process handles both strings and lists of strings
    """
    from src.data_processor import remove_spaces_in_names, normalize_text
    
    if isinstance(text_input, str):
        # Test single string normalization
        # First remove spaces, then normalize to lowercase
        no_spaces = text_input.replace(' ', '')
        normalized = normalize_text(no_spaces)
        
        # Property verification: normalized text should be lowercase
        assert normalized == normalized.lower(), (
            f"Normalized text should be lowercase. Input: '{text_input}', Output: '{normalized}'"
        )
        
        # Property verification: normalized text should have no spaces
        assert ' ' not in normalized, (
            f"Normalized text should have no spaces. Input: '{text_input}', Output: '{normalized}'"
        )
        
        # Property verification: if input had uppercase, output should be different
        if any(c.isupper() for c in text_input):
            assert normalized != text_input or ' ' in text_input, (
                f"Normalization should change text with uppercase characters"
            )
    
    elif isinstance(text_input, list):
        # Test list of strings normalization
        # First remove spaces from each name
        no_spaces_list = remove_spaces_in_names(text_input)
        
        # Property verification: all spaces should be removed from names
        for original, no_spaces in zip(text_input, no_spaces_list):
            if isinstance(original, str):
                assert ' ' not in no_spaces, (
                    f"Spaces should be removed. Original: '{original}', Result: '{no_spaces}'"
                )
                assert no_spaces == original.replace(' ', ''), (
                    f"Space removal should be consistent. Original: '{original}', Result: '{no_spaces}'"
                )
        
        # Then normalize to lowercase
        normalized_list = normalize_text(no_spaces_list)
        
        # Property verification: all text should be lowercase
        for item in normalized_list:
            if isinstance(item, str):
                assert item == item.lower(), (
                    f"All text should be lowercase. Item: '{item}'"
                )
        
        # Property verification: length should be preserved
        assert len(normalized_list) == len(text_input), (
            f"Normalization should preserve list length. Input: {len(text_input)}, Output: {len(normalized_list)}"
        )
        
        # Property verification: combined process should remove spaces and lowercase
        for original, normalized in zip(text_input, normalized_list):
            if isinstance(original, str) and isinstance(normalized, str):
                expected = original.replace(' ', '').lower()
                assert normalized == expected, (
                    f"Combined normalization incorrect. Original: '{original}', Expected: '{expected}', Got: '{normalized}'"
                )



# Feature: movie-recommendation-system, Property 5: Universal tag creation
@settings(max_examples=100)
@given(
    num_movies=st.integers(min_value=1, max_value=50)
)
def test_property_universal_tag_creation(num_movies):
    """
    Property 5: Universal Tag Creation
    
    **Validates: Requirements 3.4**
    
    For any dataset of movies, the number of movies should equal the number 
    of tag entries created, ensuring every movie has tags.
    
    This test verifies that:
    1. Every movie in the dataset gets a tags field
    2. The number of tag entries equals the number of movies
    3. Tag creation is universal across all movies regardless of metadata completeness
    4. No movies are skipped during tag creation
    """
    from src.data_processor import build_tags_column
    import json
    
    # Generate test data with varying metadata completeness
    data = {
        'movie_id': list(range(1, num_movies + 1)),
        'title': [f'Movie_{i}' for i in range(1, num_movies + 1)],
        'genres': [],
        'keywords': [],
        'cast': [],
        'director': [],
        'overview': []
    }
    
    # Build metadata for each movie with varying completeness
    for i in range(1, num_movies + 1):
        # Some movies have full metadata, some have partial, some have none
        metadata_level = i % 4
        
        if metadata_level == 0:
            # Full metadata
            data['genres'].append([f'Genre{j}' for j in range(1, 3)])
            data['keywords'].append([f'Keyword{j}' for j in range(1, 3)])
            data['cast'].append([f'Actor {j}' for j in range(1, 4)])
            data['director'].append(f'Director {i}')
            data['overview'].append(f'This is an overview for movie {i}')
        elif metadata_level == 1:
            # Partial metadata (only genres and overview)
            data['genres'].append([f'Genre{j}' for j in range(1, 2)])
            data['keywords'].append([])
            data['cast'].append([])
            data['director'].append('')
            data['overview'].append(f'Overview {i}')
        elif metadata_level == 2:
            # Minimal metadata (only cast)
            data['genres'].append([])
            data['keywords'].append([])
            data['cast'].append([f'Actor {i}'])
            data['director'].append('')
            data['overview'].append('')
        else:
            # No metadata (empty fields)
            data['genres'].append([])
            data['keywords'].append([])
            data['cast'].append([])
            data['director'].append('')
            data['overview'].append('')
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Build tags column
    result_df = build_tags_column(df)
    
    # Property verification: Number of movies should equal number of tag entries
    assert len(result_df) == num_movies, (
        f"Number of tag entries ({len(result_df)}) should equal number of movies ({num_movies})"
    )
    
    # Property verification: Tags column should exist
    assert 'tags' in result_df.columns, "Tags column should be created"
    
    # Property verification: Every movie should have a tags field (even if empty)
    assert result_df['tags'].notna().all(), (
        "All movies should have a tags field (no NaN values)"
    )
    
    # Property verification: Tags should be strings
    for idx, row in result_df.iterrows():
        assert isinstance(row['tags'], str), (
            f"Tags should be a string for movie_id {row['movie_id']}, got {type(row['tags'])}"
        )
    
    # Property verification: No movies should be skipped
    original_movie_ids = set(df['movie_id'].tolist())
    result_movie_ids = set(result_df['movie_id'].tolist())
    assert original_movie_ids == result_movie_ids, (
        f"All movie IDs should be preserved. "
        f"Missing: {original_movie_ids - result_movie_ids}, "
        f"Extra: {result_movie_ids - original_movie_ids}"
    )
    
    # Property verification: Movies with metadata should have non-empty tags
    for idx, row in result_df.iterrows():
        has_metadata = (
            (len(row['genres']) > 0) or
            (len(row['keywords']) > 0) or
            (len(row['cast']) > 0) or
            (row['director'] != '') or
            (row['overview'] != '')
        )
        
        if has_metadata:
            assert row['tags'] != '', (
                f"Movie {row['movie_id']} has metadata but empty tags"
            )
