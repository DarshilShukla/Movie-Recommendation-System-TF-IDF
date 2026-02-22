# Movie Recommendation System

A content-based movie recommendation system that suggests similar movies based on metadata analysis. The system uses the TMDB 5000 movies dataset and analyzes genres, keywords, cast, crew, and plot overviews to compute similarity scores using cosine similarity on TF-IDF vectors.

## Features

- **Content-Based Filtering**: Recommends movies based on metadata similarity (genres, keywords, cast, director, overview)
- **Interactive Web Interface**: Built with Streamlit for easy movie selection and recommendation browsing
- **Visual Recommendations**: Displays movie posters fetched from TMDB API
- **Fast Similarity Search**: Pre-computed similarity matrix for instant recommendations
- **Robust Error Handling**: Graceful handling of missing data, API failures, and edge cases
- **Property-Based Testing**: Comprehensive test suite with 14 correctness properties validated using Hypothesis

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Kaggle account (for dataset download)
- TMDB API key (for poster retrieval)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd movie-recommendation-system
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Kaggle API credentials** (for dataset download)
   
   - Create a Kaggle account at [https://www.kaggle.com](https://www.kaggle.com)
   - Go to your account settings: [https://www.kaggle.com/settings](https://www.kaggle.com/settings)
   - Scroll to the "API" section and click "Create New API Token"
   - This downloads `kaggle.json` with your credentials
   - Place `kaggle.json` in the appropriate location:
     - **Linux/Mac**: `~/.kaggle/kaggle.json`
     - **Windows**: `C:\Users\<username>\.kaggle\kaggle.json`
   - Set file permissions (Linux/Mac only):
     ```bash
     chmod 600 ~/.kaggle/kaggle.json
     ```

4. **Obtain TMDB API key** (for poster retrieval)
   
   - Create a free account at [https://www.themoviedb.org](https://www.themoviedb.org)
   - Go to Settings → API
   - Request an API key (choose "Developer" option)
   - Copy your API key (v3 auth)

5. **Configure environment variables**
   
   Create a `.env` file in the project root:
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` and add your TMDB API key:
   ```
   TMDB_API_KEY=your_api_key_here
   ```

6. **Download and prepare the dataset**
   
   Run the data preparation script:
   ```bash
   python prepare_data.py
   ```
   
   This script will:
   - Download the TMDB 5000 movies dataset from Kaggle
   - Process and clean the data
   - Extract metadata (genres, keywords, cast, crew, overview)
   - Create normalized tags
   - Compute TF-IDF vectors
   - Generate similarity matrix
   - Save processed data to `data/processed/`

## Usage

### Running Locally

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

**How to use:**
1. Select a movie from the dropdown menu
2. Click "Get Recommendations"
3. Browse the recommended movies with their posters

### Running on Deployed Version

If the application is deployed to Heroku or another platform, simply visit the deployed URL. The interface works the same way as the local version.

**Deployed URL**: `https://your-app-name.herokuapp.com` (update with actual URL)

## Environment Variables

The following environment variables are required:

| Variable | Description | Required | Default |
|----------|-------------|----------|---------|
| `TMDB_API_KEY` | TMDB API key for fetching movie posters | Yes | None |
| `PORT` | Port for the web server (set by Heroku) | No | 8501 |

## Dataset Information

This project uses the **TMDB 5000 Movie Dataset** from Kaggle:
- **Source**: [https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
- **Files**: 
  - `tmdb_5000_movies.csv` - Movie metadata (genres, keywords, overview, etc.)
  - `tmdb_5000_credits.csv` - Cast and crew information
- **Size**: ~5000 movies
- **License**: CC0: Public Domain

### Manual Dataset Download

If you prefer to download the dataset manually:

1. Visit [https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
2. Click "Download" (requires Kaggle account)
3. Extract the ZIP file
4. Place `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in the `data/` directory
5. Run the preprocessing script:
   ```bash
   python prepare_data.py
   ```

## Project Structure

```
movie-recommendation-system/
├── app.py                      # Streamlit web application
├── prepare_data.py             # Data download and preprocessing script
├── requirements.txt            # Python dependencies
├── .env.example               # Example environment variables
├── README.md                  # This file
├── src/                       # Source code modules
│   ├── data_processor.py      # Data loading and preprocessing
│   ├── vectorizer.py          # Text vectorization (TF-IDF)
│   ├── recommendation_engine.py # Similarity computation and recommendations
│   ├── poster_service.py      # TMDB API integration for posters
│   └── logging_config.py      # Logging configuration
├── tests/                     # Test suite
│   ├── test_data_processor.py
│   ├── test_data_processor_properties.py
│   ├── test_vectorizer.py
│   ├── test_vectorizer_properties.py
│   ├── test_recommendation_engine.py
│   ├── test_recommendation_engine_properties.py
│   ├── test_poster_service.py
│   ├── test_poster_service_properties.py
│   ├── test_app.py
│   └── test_logging_properties.py
├── data/                      # Dataset files
│   ├── tmdb_5000_movies.csv
│   ├── tmdb_5000_credits.csv
│   └── processed/             # Processed data (generated)
│       ├── movies_processed.pkl
│       ├── similarity_matrix.pkl
│       └── vectorizer.pkl
└── .kiro/                     # Specification documents
    └── specs/
        └── movie-recommendation-system/
            ├── requirements.md
            ├── design.md
            └── tasks.md
```

## How It Works

1. **Data Processing**: Load and merge TMDB movies and credits datasets
2. **Metadata Extraction**: Extract genres, keywords, top 3 cast members, director, and overview
3. **Tag Creation**: Combine all metadata into normalized tags (lowercase, spaces removed from names)
4. **Vectorization**: Convert tags to TF-IDF vectors (5000 features, English stop words removed)
5. **Similarity Computation**: Calculate cosine similarity between all movie pairs
6. **Recommendation**: For a selected movie, return top 5 most similar movies by similarity score
7. **Presentation**: Display recommendations with posters fetched from TMDB API

## Testing

The project includes comprehensive unit tests and property-based tests.

### Run all tests

```bash
pytest
```

### Run specific test categories

```bash
# Unit tests only
pytest tests/test_*.py -k "not properties"

# Property-based tests only
pytest tests/test_*_properties.py
```

### Test Coverage

The test suite validates 14 correctness properties:
1. Dataset merge preserves records
2. Complete metadata extraction
3. Tag field completeness
4. Text normalization consistency
5. Universal tag creation
6. Vector dimensionality consistency
7. Movie-vector mapping preservation
8. Cosine similarity range validity
9. Similarity matrix completeness
10. Self-exclusion in recommendations
11. Recommendation ranking order
12. Minimum recommendation count
13. Poster retrieval attempt
14. Error logging

## Deployment

### Heroku Deployment

The application is configured for Heroku deployment with the following files:

- `Procfile`: Defines the web process
- `setup.sh`: Streamlit configuration for Heroku
- `runtime.txt`: Specifies Python version
- `requirements.txt`: Lists all dependencies

**Deployment steps:**

1. Install Heroku CLI: [https://devcenter.heroku.com/articles/heroku-cli](https://devcenter.heroku.com/articles/heroku-cli)

2. Login to Heroku:
   ```bash
   heroku login
   ```

3. Create a new Heroku app:
   ```bash
   heroku create your-app-name
   ```

4. Set environment variables:
   ```bash
   heroku config:set TMDB_API_KEY=your_api_key_here
   ```

5. Deploy the application:
   ```bash
   git push heroku main
   ```

6. Open the deployed app:
   ```bash
   heroku open
   ```

**Note**: The processed data files (`data/processed/*.pkl`) should be committed to the repository or generated during deployment. For large datasets, consider using Heroku's persistent storage or cloud storage solutions.

## Troubleshooting

### Dataset Download Issues

- **Error: "Kaggle credentials not found"**
  - Ensure `kaggle.json` is in the correct location (`~/.kaggle/` or `C:\Users\<username>\.kaggle\`)
  - Check file permissions: `chmod 600 ~/.kaggle/kaggle.json`

- **Error: "401 Unauthorized"**
  - Your Kaggle API token may be invalid or expired
  - Generate a new token from Kaggle settings

### Poster Retrieval Issues

- **Posters not displaying**
  - Verify your TMDB API key is correct in `.env`
  - Check that the `.env` file is in the project root
  - Ensure you're using the v3 API key (not v4)

- **Rate limiting errors**
  - TMDB API has rate limits (40 requests per 10 seconds)
  - The application handles this gracefully with fallback placeholders

### Application Errors

- **"Module not found" errors**
  - Ensure all dependencies are installed: `pip install -r requirements.txt`
  - Try creating a fresh virtual environment

- **"File not found" errors**
  - Run the data preparation script: `python prepare_data.py`
  - Verify dataset files exist in `data/` directory

## License

This project is for educational purposes. The TMDB dataset is licensed under CC0: Public Domain. TMDB API usage is subject to TMDB's terms of service.

## Acknowledgments

- Dataset: [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) on Kaggle
- Poster API: [The Movie Database (TMDB)](https://www.themoviedb.org/)
- Framework: [Streamlit](https://streamlit.io/)
- Testing: [Hypothesis](https://hypothesis.readthedocs.io/)
