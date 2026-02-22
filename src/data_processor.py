"""
Data processor module for loading and merging TMDB movie datasets.

This module handles the ETL (Extract, Transform, Load) operations for the
movie recommendation system, including loading CSV files and merging datasets.
"""

import pandas as pd
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


def load_datasets(movies_path: str, credits_path: str) -> pd.DataFrame:
    """
    Load and merge TMDB movies and credits datasets.
    
    This function reads two CSV files containing movie and credits data,
    then merges them on the movie_id column to create a unified dataset.
    
    Args:
        movies_path: Path to movies CSV file
        credits_path: Path to credits CSV file
    
    Returns:
        Merged DataFrame with movie and credits data
    
    Raises:
        FileNotFoundError: If either dataset file is missing
        ValueError: If merge fails due to incompatible schemas or missing movie_id column
    
    Example:
        >>> df = load_datasets('data/movies.csv', 'data/credits.csv')
        >>> print(df.columns)
    """
    try:
        logger.info(f"Loading movies dataset from {movies_path}")
        movies_df = pd.read_csv(movies_path)
    except FileNotFoundError as e:
        error_msg = f"Movies dataset file not found: {movies_path}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg) from e
    except pd.errors.ParserError as e:
        error_msg = f"Failed to parse movies CSV file: {str(e)}"
        logger.error(error_msg)
        raise ValueError(error_msg) from e
    
    try:
        logger.info(f"Loading credits dataset from {credits_path}")
        credits_df = pd.read_csv(credits_path)
    except FileNotFoundError as e:
        error_msg = f"Credits dataset file not found: {credits_path}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg) from e
    except pd.errors.ParserError as e:
        error_msg = f"Failed to parse credits CSV file: {str(e)}"
        logger.error(error_msg)
        raise ValueError(error_msg) from e
    
    # Validate that movie_id column exists in both datasets
    if 'movie_id' not in movies_df.columns:
        error_msg = "Movies dataset is missing required 'movie_id' column"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    if 'movie_id' not in credits_df.columns:
        error_msg = "Credits dataset is missing required 'movie_id' column"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    # Merge datasets on movie_id
    try:
        logger.info("Merging movies and credits datasets on movie_id")
        merged_df = movies_df.merge(credits_df, on='movie_id', how='inner')
        logger.info(f"Successfully merged datasets. Result contains {len(merged_df)} records")
        
        if merged_df.empty:
            logger.warning("Merge resulted in empty dataset - no matching movie_ids found")
        
        return merged_df
    except Exception as e:
        error_msg = f"Failed to merge datasets: {str(e)}"
        logger.error(error_msg)
        raise ValueError(error_msg) from e


def safe_parse_json(json_str: str, default=None):
    """
    Safely parse JSON string with fallback to default value.

    Args:
        json_str: JSON string to parse
        default: Default value to return if parsing fails

    Returns:
        Parsed JSON object or default value

    Example:
        >>> safe_parse_json('[{"name": "Action"}]', [])
        [{'name': 'Action'}]
        >>> safe_parse_json(None, [])
        []
    """
    import json

    try:
        return json.loads(json_str) if pd.notna(json_str) else default
    except (json.JSONDecodeError, TypeError):
        logger.warning(f"Failed to parse JSON: {json_str}")
        return default


def get_top_cast(cast_data: str, n: int = 3):
    """
    Extract top N cast members from cast JSON data.

    Args:
        cast_data: JSON string containing cast information
        n: Number of top cast members to extract (default: 3)

    Returns:
        List of cast member names

    Example:
        >>> cast_json = '[{"name": "Sam Worthington"}, {"name": "Zoe Saldana"}]'
        >>> get_top_cast(cast_json, 2)
        ['Sam Worthington', 'Zoe Saldana']
    """
    cast_list = safe_parse_json(cast_data, [])

    if not isinstance(cast_list, list):
        return []

    # Extract names from top N cast members
    top_cast = []
    for i, cast_member in enumerate(cast_list):
        if i >= n:
            break
        if isinstance(cast_member, dict) and 'name' in cast_member:
            top_cast.append(cast_member['name'])

    return top_cast


def get_director(crew_data: str):
    """
    Extract director name from crew JSON data.

    Args:
        crew_data: JSON string containing crew information

    Returns:
        Director name or empty string if not found

    Example:
        >>> crew_json = '[{"name": "James Cameron", "job": "Director"}]'
        >>> get_director(crew_json)
        'James Cameron'
    """
    crew_list = safe_parse_json(crew_data, [])

    if not isinstance(crew_list, list):
        return ''

    # Find director in crew list
    for crew_member in crew_list:
        if isinstance(crew_member, dict) and crew_member.get('job') == 'Director':
            return crew_member.get('name', '')

    return ''


def extract_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract relevant metadata fields from raw dataset.

    This function processes the merged dataset to extract and parse
    metadata fields including genres, keywords, cast, crew, and overview.

    Args:
        df: Raw merged DataFrame

    Returns:
        DataFrame with extracted columns: movie_id, title, genres,
        keywords, cast, crew, overview

    Example:
        >>> merged_df = load_datasets('movies.csv', 'credits.csv')
        >>> processed_df = extract_metadata(merged_df)
    """
    logger.info("Extracting metadata from dataset")

    # Create a copy to avoid modifying original
    result_df = df.copy()

    # Parse JSON columns and extract names
    if 'genres' in result_df.columns:
        result_df['genres'] = result_df['genres'].apply(
            lambda x: [item['name'] for item in safe_parse_json(x, [])]
            if isinstance(safe_parse_json(x, []), list) else []
        )
    else:
        result_df['genres'] = [[] for _ in range(len(result_df))]

    if 'keywords' in result_df.columns:
        result_df['keywords'] = result_df['keywords'].apply(
            lambda x: [item['name'] for item in safe_parse_json(x, [])]
            if isinstance(safe_parse_json(x, []), list) else []
        )
    else:
        result_df['keywords'] = [[] for _ in range(len(result_df))]

    # Extract top 3 cast members
    if 'cast' in result_df.columns:
        result_df['cast'] = result_df['cast'].apply(lambda x: get_top_cast(x, 3))
    else:
        result_df['cast'] = [[] for _ in range(len(result_df))]

    # Extract director from crew
    if 'crew' in result_df.columns:
        result_df['director'] = result_df['crew'].apply(get_director)
    else:
        result_df['director'] = ['' for _ in range(len(result_df))]

    # Handle overview field - replace NaN with empty string
    if 'overview' in result_df.columns:
        result_df['overview'] = result_df['overview'].fillna('')
    else:
        result_df['overview'] = ['' for _ in range(len(result_df))]

    # Select and return relevant columns
    required_columns = ['movie_id', 'title', 'genres', 'keywords', 'cast', 'director', 'overview']

    # Ensure all required columns exist
    for col in required_columns:
        if col not in result_df.columns:
            if col == 'movie_id':
                raise ValueError(f"Required column '{col}' not found in dataset")
            elif col == 'title':
                result_df['title'] = ['' for _ in range(len(result_df))]
            # Other columns already handled above

    logger.info(f"Successfully extracted metadata for {len(result_df)} movies")

    return result_df[required_columns]



def safe_parse_json(json_str: str, default=None):
    """
    Safely parse JSON string with fallback to default value.
    
    Args:
        json_str: JSON string to parse
        default: Default value to return if parsing fails
    
    Returns:
        Parsed JSON object or default value
    
    Example:
        >>> safe_parse_json('[{"name": "Action"}]', [])
        [{'name': 'Action'}]
        >>> safe_parse_json(None, [])
        []
    """
    import json
    
    try:
        return json.loads(json_str) if pd.notna(json_str) else default
    except (json.JSONDecodeError, TypeError):
        logger.warning(f"Failed to parse JSON: {json_str}")
        return default


def get_top_cast(cast_data: str, n: int = 3):
    """
    Extract top N cast members from cast JSON data.
    
    Args:
        cast_data: JSON string containing cast information
        n: Number of top cast members to extract (default: 3)
    
    Returns:
        List of cast member names
    
    Example:
        >>> cast_json = '[{"name": "Sam Worthington"}, {"name": "Zoe Saldana"}]'
        >>> get_top_cast(cast_json, 2)
        ['Sam Worthington', 'Zoe Saldana']
    """
    cast_list = safe_parse_json(cast_data, [])
    
    if not isinstance(cast_list, list):
        return []
    
    # Extract names from top N cast members
    top_cast = []
    for i, cast_member in enumerate(cast_list):
        if i >= n:
            break
        if isinstance(cast_member, dict) and 'name' in cast_member:
            top_cast.append(cast_member['name'])
    
    return top_cast


def get_director(crew_data: str):
    """
    Extract director name from crew JSON data.
    
    Args:
        crew_data: JSON string containing crew information
    
    Returns:
        Director name or empty string if not found
    
    Example:
        >>> crew_json = '[{"name": "James Cameron", "job": "Director"}]'
        >>> get_director(crew_json)
        'James Cameron'
    """
    crew_list = safe_parse_json(crew_data, [])
    
    if not isinstance(crew_list, list):
        return ''
    
    # Find director in crew list
    for crew_member in crew_list:
        if isinstance(crew_member, dict) and crew_member.get('job') == 'Director':
            return crew_member.get('name', '')
    
    return ''


def extract_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract relevant metadata fields from raw dataset.
    
    This function processes the merged dataset to extract and parse
    metadata fields including genres, keywords, cast, crew, and overview.
    
    Args:
        df: Raw merged DataFrame
    
    Returns:
        DataFrame with extracted columns: movie_id, title, genres, 
        keywords, cast, crew, overview
    
    Example:
        >>> merged_df = load_datasets('movies.csv', 'credits.csv')
        >>> processed_df = extract_metadata(merged_df)
    """
    logger.info("Extracting metadata from dataset")
    
    # Create a copy to avoid modifying original
    result_df = df.copy()
    
    # Parse JSON columns and extract names
    if 'genres' in result_df.columns:
        result_df['genres'] = result_df['genres'].apply(
            lambda x: [item['name'] for item in safe_parse_json(x, [])] 
            if isinstance(safe_parse_json(x, []), list) else []
        )
    else:
        result_df['genres'] = [[] for _ in range(len(result_df))]
    
    if 'keywords' in result_df.columns:
        result_df['keywords'] = result_df['keywords'].apply(
            lambda x: [item['name'] for item in safe_parse_json(x, [])] 
            if isinstance(safe_parse_json(x, []), list) else []
        )
    else:
        result_df['keywords'] = [[] for _ in range(len(result_df))]
    
    # Extract top 3 cast members
    if 'cast' in result_df.columns:
        result_df['cast'] = result_df['cast'].apply(lambda x: get_top_cast(x, 3))
    else:
        result_df['cast'] = [[] for _ in range(len(result_df))]
    
    # Extract director from crew
    if 'crew' in result_df.columns:
        result_df['director'] = result_df['crew'].apply(get_director)
    else:
        result_df['director'] = ['' for _ in range(len(result_df))]
    
    # Handle overview field - replace NaN with empty string
    if 'overview' in result_df.columns:
        result_df['overview'] = result_df['overview'].fillna('')
    else:
        result_df['overview'] = ['' for _ in range(len(result_df))]
    
    # Select and return relevant columns
    required_columns = ['movie_id', 'title', 'genres', 'keywords', 'cast', 'director', 'overview']
    
    # Ensure all required columns exist
    for col in required_columns:
        if col not in result_df.columns:
            if col == 'movie_id':
                raise ValueError(f"Required column '{col}' not found in dataset")
            elif col == 'title':
                result_df['title'] = ['' for _ in range(len(result_df))]
            # Other columns already handled above
    
    logger.info(f"Successfully extracted metadata for {len(result_df)} movies")
    
    return result_df[required_columns]


def remove_spaces_in_names(names):
    """
    Remove spaces from multi-word names to create single tokens.
    
    This function processes a list of names (cast, crew, keywords) and removes
    spaces to ensure multi-word names are treated as single tokens during
    vectorization.
    
    Args:
        names: List of names or strings
    
    Returns:
        List of names with spaces removed
    
    Example:
        >>> remove_spaces_in_names(["Sam Worthington", "Zoe Saldana"])
        ['SamWorthington', 'ZoeSaldana']
        >>> remove_spaces_in_names(["Science Fiction", "Action"])
        ['ScienceFiction', 'Action']
    """
    if not isinstance(names, list):
        return []
    
    return [name.replace(' ', '') for name in names if isinstance(name, str)]


def normalize_text(text):
    """
    Normalize text by converting to lowercase.
    
    Args:
        text: Input text string or list of strings
    
    Returns:
        Normalized text in lowercase (string or list)
    
    Example:
        >>> normalize_text("Action Adventure")
        'action adventure'
        >>> normalize_text(["Action", "Adventure"])
        ['action', 'adventure']
    """
    if isinstance(text, str):
        return text.lower()
    elif isinstance(text, list):
        return [item.lower() if isinstance(item, str) else item for item in text]
    else:
        return text


def create_tags(row):
    """
    Combine all metadata fields into a single tags string.
    
    This function takes a DataFrame row and combines genres, keywords, cast,
    director, and overview into a unified tags string for vectorization.
    
    Args:
        row: DataFrame row containing metadata fields
    
    Returns:
        Space-separated string of all tags
    
    Example:
        >>> row = pd.Series({
        ...     'genres': ['Action', 'Adventure'],
        ...     'keywords': ['space', 'alien'],
        ...     'cast': ['SamWorthington', 'ZoeSaldana'],
        ...     'director': 'JamesCameron',
        ...     'overview': 'A marine on an alien planet'
        ... })
        >>> create_tags(row)
        'action adventure space alien samworthington zoesaldana jamescameron a marine on an alien planet'
    """
    tags = []
    
    # Add genres
    if 'genres' in row and isinstance(row['genres'], list):
        genres = remove_spaces_in_names(row['genres'])
        tags.extend(normalize_text(genres))
    
    # Add keywords
    if 'keywords' in row and isinstance(row['keywords'], list):
        keywords = remove_spaces_in_names(row['keywords'])
        tags.extend(normalize_text(keywords))
    
    # Add cast
    if 'cast' in row and isinstance(row['cast'], list):
        cast = remove_spaces_in_names(row['cast'])
        tags.extend(normalize_text(cast))
    
    # Add director
    if 'director' in row and isinstance(row['director'], str) and row['director']:
        director = row['director'].replace(' ', '')
        tags.append(normalize_text(director))
    
    # Add overview
    if 'overview' in row and isinstance(row['overview'], str) and row['overview']:
        tags.append(normalize_text(row['overview']))
    
    return ' '.join(tags)


def build_tags_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add tags column to DataFrame combining all metadata.
    
    This function processes a DataFrame with metadata columns and adds
    a new 'tags' column containing the combined and normalized metadata
    for each movie.
    
    Args:
        df: DataFrame with metadata columns (genres, keywords, cast, director, overview)
    
    Returns:
        DataFrame with additional 'tags' column
    
    Example:
        >>> df = extract_metadata(merged_df)
        >>> df_with_tags = build_tags_column(df)
        >>> print(df_with_tags['tags'].head())
    """
    logger.info("Building tags column from metadata")
    
    # Create a copy to avoid modifying original
    result_df = df.copy()
    
    # Apply create_tags to each row
    result_df['tags'] = result_df.apply(create_tags, axis=1)
    
    logger.info(f"Successfully created tags for {len(result_df)} movies")
    
    return result_df
