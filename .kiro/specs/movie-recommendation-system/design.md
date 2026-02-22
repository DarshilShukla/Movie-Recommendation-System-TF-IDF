# Design Document: Movie Recommendation System

## Overview

The movie recommendation system is a content-based filtering application that suggests similar movies based on metadata analysis. The system processes TMDB movie data, extracts and normalizes metadata features, computes similarity using cosine distance on vectorized text, and presents recommendations through a Streamlit web interface.

The architecture follows a pipeline pattern: data loading → preprocessing → feature engineering → vectorization → similarity computation → recommendation retrieval → presentation. This design emphasizes simplicity and maintainability while providing accurate content-based recommendations.

## Architecture

The system consists of five main components organized in a layered architecture:

```
┌─────────────────────────────────────────────────────────┐
│                   Web Interface Layer                    │
│                    (Streamlit App)                       │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│                 Recommendation Engine                    │
│            (Similarity Search & Ranking)                 │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│                  Vectorization Layer                     │
│              (TF-IDF / Bag-of-Words)                     │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│                   Data Processor                         │
│         (ETL: Extract, Transform, Load)                  │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│                   External Services                      │
│            (TMDB Dataset, Poster API)                    │
└─────────────────────────────────────────────────────────┘
```

### Component Interaction Flow

1. **Initialization**: Data Processor loads and preprocesses TMDB datasets
2. **Feature Engineering**: Tags are created and normalized from metadata
3. **Vectorization**: Text tags are converted to numerical vectors
4. **Similarity Computation**: Cosine similarity matrix is computed
5. **User Interaction**: Web interface captures movie selection
6. **Recommendation**: Engine retrieves top similar movies
7. **Presentation**: Results with posters are displayed to user

## Components and Interfaces

### 1. Data Processor

**Responsibility**: Load, merge, and preprocess TMDB movie datasets.

**Key Functions**:

```python
def load_datasets(movies_path: str, credits_path: str) -> DataFrame:
    """
    Load and merge TMDB movies and credits datasets.
    
    Args:
        movies_path: Path to movies CSV file
        credits_path: Path to credits CSV file
    
    Returns:
        Merged DataFrame with movie and credits data
    
    Raises:
        FileNotFoundError: If dataset files are missing
        ValueError: If merge fails due to incompatible schemas
    """

def extract_metadata(df: DataFrame) -> DataFrame:
    """
    Extract relevant metadata fields from raw dataset.
    
    Args:
        df: Raw merged DataFrame
    
    Returns:
        DataFrame with extracted columns: movie_id, title, genres, 
        keywords, cast, crew, overview
    """

def parse_json_column(column: Series, field: str) -> Series:
    """
    Parse JSON-formatted columns and extract specific fields.
    
    Args:
        column: Series containing JSON strings
        field: Field name to extract from JSON
    
    Returns:
        Series with extracted and parsed values
    """

def get_top_cast(cast_data: str, n: int = 3) -> List[str]:
    """
    Extract top N cast members from cast JSON data.
    
    Args:
        cast_data: JSON string containing cast information
        n: Number of top cast members to extract
    
    Returns:
        List of cast member names
    """

def get_director(crew_data: str) -> str:
    """
    Extract director name from crew JSON data.
    
    Args:
        crew_data: JSON string containing crew information
    
    Returns:
        Director name or empty string if not found
    """
```

**Data Transformations**:
- Parse JSON-formatted columns (genres, keywords, cast, crew)
- Extract top 3 cast members by order
- Extract director from crew list
- Handle missing values by replacing with empty strings or empty lists

### 2. Feature Engineering Module

**Responsibility**: Create and normalize tags from metadata for vectorization.

**Key Functions**:

```python
def create_tags(row: Series) -> str:
    """
    Combine all metadata fields into a single tags string.
    
    Args:
        row: DataFrame row containing metadata fields
    
    Returns:
        Space-separated string of all tags
    """

def normalize_text(text: str) -> str:
    """
    Normalize text by removing spaces and converting to lowercase.
    
    Args:
        text: Input text string
    
    Returns:
        Normalized text with spaces removed and lowercase
    """

def remove_spaces_in_names(names: List[str]) -> List[str]:
    """
    Remove spaces from multi-word names to create single tokens.
    
    Args:
        names: List of names (cast, crew, keywords)
    
    Returns:
        List of names with spaces removed
    
    Example:
        ["Sam Worthington", "Zoe Saldana"] -> ["SamWorthington", "ZoeSaldana"]
    """

def build_tags_column(df: DataFrame) -> DataFrame:
    """
    Add tags column to DataFrame combining all metadata.
    
    Args:
        df: DataFrame with metadata columns
    
    Returns:
        DataFrame with additional 'tags' column
    """
```

**Tag Creation Process**:
1. Combine genres, keywords, cast (top 3), director, and overview
2. Remove spaces from multi-word names (e.g., "Sam Worthington" → "SamWorthington")
3. Convert all text to lowercase
4. Join all elements with spaces to create final tags string

### 3. Vectorization Layer

**Responsibility**: Convert text tags into numerical vectors for similarity computation.

**Key Functions**:

```python
def create_vectorizer(max_features: int = 5000) -> CountVectorizer:
    """
    Create and configure text vectorizer.
    
    Args:
        max_features: Maximum number of features to extract
    
    Returns:
        Configured CountVectorizer or TfidfVectorizer instance
    """

def fit_transform_tags(tags: Series, vectorizer: CountVectorizer) -> sparse_matrix:
    """
    Fit vectorizer on tags and transform to vector representation.
    
    Args:
        tags: Series containing tag strings
        vectorizer: Vectorizer instance
    
    Returns:
        Sparse matrix of shape (n_movies, n_features)
    """
```

**Vectorization Approach**:
- Use scikit-learn's CountVectorizer (Bag-of-Words) or TfidfVectorizer
- Configure max_features to limit vocabulary size (e.g., 5000 most common words)
- Use stop_words='english' to remove common words
- Output: Sparse matrix where each row represents a movie vector

### 4. Recommendation Engine

**Responsibility**: Compute similarity and generate movie recommendations.

**Key Functions**:

```python
def compute_similarity_matrix(vectors: sparse_matrix) -> ndarray:
    """
    Compute cosine similarity matrix for all movie pairs.
    
    Args:
        vectors: Sparse matrix of movie vectors
    
    Returns:
        2D array of shape (n_movies, n_movies) with similarity scores
    """

def get_movie_index(title: str, df: DataFrame) -> int:
    """
    Get index of movie by title.
    
    Args:
        title: Movie title
        df: DataFrame containing movies
    
    Returns:
        Index of movie in DataFrame
    
    Raises:
        ValueError: If movie title not found
    """

def recommend_movies(
    movie_title: str,
    similarity_matrix: ndarray,
    df: DataFrame,
    n: int = 5
) -> List[Dict[str, Any]]:
    """
    Generate top N movie recommendations based on similarity.
    
    Args:
        movie_title: Title of selected movie
        similarity_matrix: Precomputed similarity matrix
        df: DataFrame containing movie data
        n: Number of recommendations to return
    
    Returns:
        List of dictionaries containing recommended movie information
        Each dict contains: title, movie_id, similarity_score
    
    Raises:
        ValueError: If movie_title not found in dataset
    """
```

**Recommendation Algorithm**:
1. Find index of selected movie in dataset
2. Retrieve similarity scores for that movie from similarity matrix
3. Sort movies by similarity score (descending)
4. Exclude the selected movie itself
5. Return top N movies with highest similarity scores

### 5. Web Interface (Streamlit)

**Responsibility**: Provide user interface for movie selection and recommendation display.

**Key Functions**:

```python
def initialize_app() -> Tuple[DataFrame, ndarray]:
    """
    Initialize application by loading data and computing similarity.
    
    Returns:
        Tuple of (movies_dataframe, similarity_matrix)
    """

def display_movie_selector(movies: List[str]) -> str:
    """
    Display movie selection dropdown.
    
    Args:
        movies: List of available movie titles
    
    Returns:
        Selected movie title
    """

def fetch_poster(movie_id: int) -> str:
    """
    Fetch movie poster URL from TMDB API.
    
    Args:
        movie_id: TMDB movie ID
    
    Returns:
        URL of movie poster image or placeholder URL
    """

def display_recommendations(recommendations: List[Dict[str, Any]]) -> None:
    """
    Display recommended movies with posters in grid layout.
    
    Args:
        recommendations: List of recommended movie dictionaries
    """
```

**UI Components**:
- Title and description
- Movie selection dropdown (searchable)
- "Get Recommendations" button
- Grid layout displaying recommended movies with posters
- Loading indicators during processing

### 6. Poster Service

**Responsibility**: Retrieve movie poster images from TMDB API.

**Key Functions**:

```python
def get_tmdb_poster_url(movie_id: int, api_key: str) -> Optional[str]:
    """
    Retrieve poster URL from TMDB API.
    
    Args:
        movie_id: TMDB movie ID
        api_key: TMDB API key
    
    Returns:
        Full poster URL or None if not available
    """

def get_placeholder_image() -> str:
    """
    Return placeholder image URL for missing posters.
    
    Returns:
        URL of placeholder image
    """
```

**API Integration**:
- Use TMDB API v3 for poster retrieval
- Endpoint: `https://api.themoviedb.org/3/movie/{movie_id}`
- Construct full poster URL: `https://image.tmdb.org/t/p/w500/{poster_path}`
- Handle rate limiting and network errors gracefully

## Data Models

### Movie Record

```python
@dataclass
class Movie:
    """Represents a movie with metadata."""
    movie_id: int
    title: str
    genres: List[str]
    keywords: List[str]
    cast: List[str]  # Top 3 actors
    director: str
    overview: str
    tags: str  # Processed and normalized tags
    poster_path: Optional[str] = None
```

### Recommendation Result

```python
@dataclass
class Recommendation:
    """Represents a movie recommendation."""
    movie_id: int
    title: str
    similarity_score: float
    poster_url: Optional[str] = None
```

### Dataset Schema

**Input: tmdb_5000_movies.csv**
- movie_id (int)
- title (str)
- genres (JSON string)
- keywords (JSON string)
- overview (str)
- Other fields (budget, revenue, etc.)

**Input: tmdb_5000_credits.csv**
- movie_id (int)
- cast (JSON string)
- crew (JSON string)

**Processed DataFrame Schema**
- movie_id (int)
- title (str)
- genres (List[str])
- keywords (List[str])
- cast (List[str])
- director (str)
- overview (str)
- tags (str)

## Correctness Properties


*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Dataset Merge Preserves Records

*For any* two valid datasets with matching movie IDs, merging them should preserve all records from both datasets without data loss.

**Validates: Requirements 1.2, 1.4**

### Property 2: Complete Metadata Extraction

*For any* valid movie record with metadata fields, processing should extract all required fields (genres, keywords, top 3 cast, director, overview) and populate them in the output.

**Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5**

### Property 3: Tag Field Completeness

*For any* movie record, the generated tags field should contain elements from all available metadata fields (genres, keywords, cast, director, overview).

**Validates: Requirements 3.1**

### Property 4: Text Normalization Consistency

*For any* input text containing spaces and mixed case, the normalized output should have all spaces removed from multi-word tokens and all characters converted to lowercase.

**Validates: Requirements 3.2, 3.3**

### Property 5: Universal Tag Creation

*For any* dataset of movies, the number of movies should equal the number of tag entries created, ensuring every movie has tags.

**Validates: Requirements 3.4**

### Property 6: Vector Dimensionality Consistency

*For any* set of movie tags vectorized together, all resulting vectors should have identical dimensionality.

**Validates: Requirements 4.2**

### Property 7: Movie-Vector Mapping Preservation

*For any* movie in the dataset, retrieving its vector using its identifier should return the vector corresponding to that movie's tags.

**Validates: Requirements 4.3**

### Property 8: Cosine Similarity Range Validity

*For any* two movie vectors, the computed cosine similarity score should be in the valid range [-1, 1], with most content-based similarities being non-negative.

**Validates: Requirements 5.1**

### Property 9: Similarity Matrix Completeness

*For any* movie in the dataset, the similarity matrix should contain similarity scores comparing it to all other movies in the dataset.

**Validates: Requirements 5.2**

### Property 10: Self-Exclusion in Recommendations

*For any* movie selected for recommendations, the returned recommendation list should not contain the selected movie itself.

**Validates: Requirements 6.2**

### Property 11: Recommendation Ranking Order

*For any* list of recommendations, the similarity scores should be in descending order (highest similarity first).

**Validates: Requirements 6.3**

### Property 12: Minimum Recommendation Count

*For any* dataset with at least 6 movies, requesting recommendations for any movie should return at least 5 recommendations.

**Validates: Requirements 6.4**

### Property 13: Poster Retrieval Attempt

*For any* recommended movie with a valid movie ID, the system should attempt to retrieve a poster image.

**Validates: Requirements 8.2, 9.1**

### Property 14: Error Logging

*For any* error condition encountered during system operation, an error log entry should be created with relevant diagnostic information.

**Validates: Requirements 11.4**

## Error Handling

The system implements comprehensive error handling at each layer:

### Data Loading Errors

- **Missing Files**: Raise `FileNotFoundError` with descriptive message indicating which file is missing
- **Corrupt Data**: Catch parsing exceptions and provide clear error messages
- **Schema Mismatches**: Validate expected columns exist before processing

```python
try:
    movies_df = pd.read_csv(movies_path)
    credits_df = pd.read_csv(credits_path)
except FileNotFoundError as e:
    raise FileNotFoundError(f"Required dataset file not found: {e.filename}")
except pd.errors.ParserError as e:
    raise ValueError(f"Failed to parse CSV file: {str(e)}")
```

### Data Processing Errors

- **Missing Metadata**: Replace null/missing values with empty strings or empty lists
- **JSON Parsing Failures**: Catch JSON decode errors and return empty values
- **Invalid Data Types**: Validate data types and convert or skip invalid records

```python
def safe_parse_json(json_str: str, default: Any = None) -> Any:
    """Safely parse JSON string with fallback to default value."""
    try:
        return json.loads(json_str) if pd.notna(json_str) else default
    except (json.JSONDecodeError, TypeError):
        return default
```

### Recommendation Errors

- **Invalid Movie Title**: Raise `ValueError` with message suggesting valid titles
- **Empty Dataset**: Check dataset size before computing recommendations
- **Insufficient Movies**: Return fewer recommendations if dataset is small

```python
def get_movie_index(title: str, df: DataFrame) -> int:
    """Get movie index with helpful error message."""
    matches = df[df['title'] == title]
    if matches.empty:
        available = df['title'].head(5).tolist()
        raise ValueError(
            f"Movie '{title}' not found. "
            f"Available movies include: {', '.join(available)}"
        )
    return matches.index[0]
```

### API and Network Errors

- **Poster API Failures**: Return placeholder image URL on network errors
- **Timeout Handling**: Set reasonable timeouts for API requests
- **Rate Limiting**: Implement exponential backoff for rate-limited requests

```python
def fetch_poster(movie_id: int, timeout: int = 5) -> str:
    """Fetch poster with error handling and fallback."""
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}",
            params={"api_key": API_KEY},
            timeout=timeout
        )
        response.raise_for_status()
        data = response.json()
        poster_path = data.get('poster_path')
        return f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else PLACEHOLDER_URL
    except (requests.RequestException, KeyError, ValueError):
        return PLACEHOLDER_URL
```

### UI Error Handling

- **Display User-Friendly Messages**: Convert technical errors to readable messages
- **Graceful Degradation**: Show partial results if some components fail
- **Error Notifications**: Use Streamlit's error/warning components

```python
try:
    recommendations = recommend_movies(selected_movie, similarity_matrix, df)
    display_recommendations(recommendations)
except ValueError as e:
    st.error(f"Error: {str(e)}")
except Exception as e:
    st.error("An unexpected error occurred. Please try again.")
    logging.error(f"Recommendation error: {str(e)}", exc_info=True)
```

## Testing Strategy

The testing strategy employs a dual approach combining unit tests for specific scenarios and property-based tests for universal correctness properties.

### Testing Framework

- **Unit Testing**: pytest for example-based tests and edge cases
- **Property-Based Testing**: Hypothesis (Python) for property-based tests
- **UI Testing**: Streamlit testing utilities for interface validation
- **Integration Testing**: End-to-end tests with sample datasets

### Unit Testing Approach

Unit tests focus on specific examples, edge cases, and integration points:

**Data Processing Tests**:
- Test loading with valid dataset files
- Test handling of missing files (error case)
- Test JSON parsing with malformed data (edge case)
- Test extraction with null/missing values (edge case)

**Feature Engineering Tests**:
- Test tag creation with complete metadata (example)
- Test space removal in names (example: "Sam Worthington" → "SamWorthington")
- Test lowercase conversion (example)
- Test handling of empty metadata fields (edge case)

**Recommendation Tests**:
- Test recommendations for known movie (example)
- Test error handling for invalid movie title (error case)
- Test recommendations with small dataset (edge case)

**UI Tests**:
- Test movie selector displays titles (example)
- Test recommendation display with valid data (example)
- Test error message display (error case)

**Poster Service Tests**:
- Test poster retrieval with valid movie ID (example)
- Test fallback to placeholder on API failure (error case)
- Test network timeout handling (edge case)

### Property-Based Testing Approach

Property tests validate universal correctness properties across randomized inputs. Each test runs a minimum of 100 iterations to ensure comprehensive coverage.

**Configuration**:
```python
from hypothesis import given, settings, strategies as st

@settings(max_examples=100)
@given(...)
def test_property_name(...):
    # Feature: movie-recommendation-system, Property N: [property text]
    ...
```

**Property Test Suite**:

1. **Dataset Merge Preserves Records** (Property 1)
   - Generate random movie and credit datasets
   - Verify merge preserves all records
   - Tag: *Feature: movie-recommendation-system, Property 1: Dataset merge preserves records*

2. **Complete Metadata Extraction** (Property 2)
   - Generate random movie records with all metadata fields
   - Verify all fields are extracted
   - Tag: *Feature: movie-recommendation-system, Property 2: Complete metadata extraction*

3. **Tag Field Completeness** (Property 3)
   - Generate random movie records
   - Verify tags contain elements from all metadata fields
   - Tag: *Feature: movie-recommendation-system, Property 3: Tag field completeness*

4. **Text Normalization Consistency** (Property 4)
   - Generate random text with spaces and mixed case
   - Verify normalization removes spaces and lowercases
   - Tag: *Feature: movie-recommendation-system, Property 4: Text normalization consistency*

5. **Universal Tag Creation** (Property 5)
   - Generate random datasets of varying sizes
   - Verify number of movies equals number of tags
   - Tag: *Feature: movie-recommendation-system, Property 5: Universal tag creation*

6. **Vector Dimensionality Consistency** (Property 6)
   - Generate random tag sets
   - Verify all vectors have same dimensionality
   - Tag: *Feature: movie-recommendation-system, Property 6: Vector dimensionality consistency*

7. **Movie-Vector Mapping Preservation** (Property 7)
   - Generate random movies and vectorize
   - Verify each movie's vector can be retrieved by ID
   - Tag: *Feature: movie-recommendation-system, Property 7: Movie-vector mapping preservation*

8. **Cosine Similarity Range Validity** (Property 8)
   - Generate random movie vectors
   - Verify similarity scores in range [-1, 1]
   - Tag: *Feature: movie-recommendation-system, Property 8: Cosine similarity range validity*

9. **Similarity Matrix Completeness** (Property 9)
   - Generate random movie datasets
   - Verify similarity matrix has entries for all pairs
   - Tag: *Feature: movie-recommendation-system, Property 9: Similarity matrix completeness*

10. **Self-Exclusion in Recommendations** (Property 10)
    - Generate random movie selections
    - Verify selected movie not in recommendations
    - Tag: *Feature: movie-recommendation-system, Property 10: Self-exclusion in recommendations*

11. **Recommendation Ranking Order** (Property 11)
    - Generate random recommendations
    - Verify scores in descending order
    - Tag: *Feature: movie-recommendation-system, Property 11: Recommendation ranking order*

12. **Minimum Recommendation Count** (Property 12)
    - Generate datasets with sufficient movies
    - Verify at least 5 recommendations returned
    - Tag: *Feature: movie-recommendation-system, Property 12: Minimum recommendation count*

13. **Poster Retrieval Attempt** (Property 13)
    - Generate random movie IDs
    - Verify poster retrieval is attempted
    - Tag: *Feature: movie-recommendation-system, Property 13: Poster retrieval attempt*

14. **Error Logging** (Property 14)
    - Generate random error conditions
    - Verify log entries are created
    - Tag: *Feature: movie-recommendation-system, Property 14: Error logging*

### Test Data Strategy

- **Real Dataset Subset**: Use small subset of TMDB data for integration tests
- **Synthetic Data**: Generate random but valid movie records for property tests
- **Edge Cases**: Explicitly test empty datasets, single movie, missing fields
- **Mock External Services**: Mock TMDB API for poster retrieval tests

### Continuous Testing

- Run unit tests on every commit
- Run property tests in CI/CD pipeline
- Monitor test coverage (target: >80% for core logic)
- Include performance benchmarks for similarity computation

### Testing Priorities

1. **Critical Path**: Data loading → preprocessing → vectorization → recommendations
2. **Error Handling**: All error conditions should be tested
3. **Edge Cases**: Empty data, missing fields, invalid inputs
4. **Properties**: All 14 correctness properties must have corresponding tests
5. **Integration**: End-to-end flow from movie selection to recommendation display
