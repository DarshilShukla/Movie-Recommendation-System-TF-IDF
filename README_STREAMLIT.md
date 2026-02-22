# Movie Recommendation System - Streamlit UI

## Overview

This Streamlit application provides a web interface for the content-based movie recommendation system. Users can select a movie and receive recommendations for similar movies based on metadata similarity.

## Features

- **Movie Selection**: Searchable dropdown with all available movie titles
- **Recommendations**: Displays top 5 similar movies with similarity scores
- **Movie Posters**: Fetches and displays movie posters from TMDB API
- **Error Handling**: User-friendly error messages for common issues
- **Caching**: Efficient data loading with Streamlit's caching mechanism

## Prerequisites

1. **Dataset Files**: Download the TMDB 5000 Movie Dataset from Kaggle
   - Place `tmdb_5000_movies.csv` in the `data/` directory
   - Place `tmdb_5000_credits.csv` in the `data/` directory

2. **TMDB API Key**: Get a free API key from [TMDB](https://www.themoviedb.org/settings/api)
   - Set the environment variable: `TMDB_API_KEY=your_api_key_here`

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Running the Application

### Local Development

```bash
# Set your TMDB API key
export TMDB_API_KEY=your_api_key_here  # Linux/Mac
set TMDB_API_KEY=your_api_key_here     # Windows CMD
$env:TMDB_API_KEY="your_api_key_here"  # Windows PowerShell

# Run the Streamlit app
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### Using the Application

1. **Select a Movie**: Use the dropdown to search and select a movie
2. **Get Recommendations**: Click the "Get Recommendations" button
3. **View Results**: Browse the recommended movies with their posters and similarity scores

## UI Components

### Initialize App (`initialize_app()`)
- Loads and processes the TMDB datasets
- Computes similarity matrix
- Cached for performance (runs once per session)

### Movie Selection UI
- Searchable selectbox with all movie titles
- Sorted alphabetically for easy browsing
- Visual feedback during selection

### Recommendation Display UI
- Grid layout with 5 columns
- Movie titles and similarity percentages
- Movie posters with fallback to placeholder
- Loading indicators during processing

### Error Handling
- Missing dataset files: Clear instructions on what's needed
- Invalid movie selection: Helpful error messages
- Poster fetch failures: Graceful fallback to placeholder
- Unexpected errors: User-friendly messages with logging

## Testing

Run the UI component tests:

```bash
# Run all UI tests
python -m pytest tests/test_app.py -v

# Run specific test class
python -m pytest tests/test_app.py::TestMovieSelector -v
```

## Architecture

```
app.py
├── initialize_app()          # Data loading and preprocessing (cached)
├── main()                     # Main application entry point
│   ├── Movie Selection UI    # Dropdown selector
│   ├── Get Recommendations   # Button trigger
│   └── Display Results       # Grid layout with posters
└── Error Handling            # User-friendly error messages
```

## Configuration

### Streamlit Configuration

The app uses the following Streamlit configuration:
- Page title: "Movie Recommendation System"
- Page icon: 🎬
- Layout: Wide mode for better grid display

### Caching

The `initialize_app()` function uses `@st.cache_data` to cache:
- Dataset loading
- Metadata extraction
- Tag creation
- Vectorization
- Similarity matrix computation

This ensures the expensive operations run only once per session.

## Troubleshooting

### Dataset Not Found
```
Error: Dataset files not found
```
**Solution**: Download the TMDB datasets and place them in the `data/` directory

### TMDB API Key Missing
```
ValueError: TMDB API key is required
```
**Solution**: Set the `TMDB_API_KEY` environment variable

### Posters Not Loading
- Check your TMDB API key is valid
- Check your internet connection
- The app will show placeholder images if posters can't be fetched

## Performance

- **Initial Load**: 5-10 seconds (one-time, cached)
- **Recommendations**: < 1 second (after initial load)
- **Poster Fetching**: 1-2 seconds per recommendation

## Requirements Validation

This implementation satisfies the following requirements:

- **Requirement 7.1**: Movie title selection component ✓
- **Requirement 7.2**: Populated with available movie titles ✓
- **Requirement 7.3**: Visual feedback during selection ✓
- **Requirement 8.1**: Display recommended movie titles ✓
- **Requirement 8.2**: Retrieve and display movie posters ✓
- **Requirement 8.3**: Handle missing posters gracefully ✓
- **Requirement 11.1**: User-friendly error messages ✓
- **Requirement 11.2**: Handle recommendation engine failures ✓
- **Requirement 11.3**: Handle data loading failures ✓
- **Requirement 12.3**: Loading indicators during processing ✓
