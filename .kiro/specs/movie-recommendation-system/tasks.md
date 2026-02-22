# Implementation Plan: Movie Recommendation System

## Overview

This implementation plan breaks down the movie recommendation system into incremental coding tasks. The approach follows a bottom-up strategy: data processing → feature engineering → vectorization → recommendation engine → web interface. Each task builds on previous work, with testing integrated throughout to validate correctness early.

## Tasks

- [x] 1. Set up project structure and dependencies
  - Create project directory structure (src/, tests/, data/)
  - Create requirements.txt with dependencies: pandas, numpy, scikit-learn, streamlit, requests, pytest, hypothesis
  - Create .gitignore for Python projects
  - Set up basic logging configuration
  - _Requirements: All_

- [x] 2. Implement data loading and merging
  - [x] 2.1 Create data_processor.py module with dataset loading functions
    - Implement `load_datasets()` to read movies and credits CSV files
    - Implement merge logic on movie_id
    - Add error handling for missing files
    - _Requirements: 1.1, 1.2, 1.3_
  
  - [x] 2.2 Write property test for dataset merge preservation
    - **Property 1: Dataset Merge Preserves Records**
    - **Validates: Requirements 1.2, 1.4**
  
  - [x] 2.3 Write unit tests for data loading
    - Test loading with valid files
    - Test error handling for missing files
    - _Requirements: 1.1, 1.3_

- [x] 3. Implement metadata extraction
  - [x] 3.1 Create metadata extraction functions
    - Implement `safe_parse_json()` for parsing JSON columns
    - Implement `get_top_cast()` to extract top 3 actors
    - Implement `get_director()` to extract director from crew
    - Implement `extract_metadata()` to process all fields
    - Handle null/missing values gracefully
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_
  
  - [x] 3.2 Write property test for complete metadata extraction
    - **Property 2: Complete Metadata Extraction**
    - **Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5**
  
  - [x] 3.3 Write unit tests for metadata extraction
    - Test JSON parsing with valid data
    - Test handling of malformed JSON (edge case)
    - Test handling of null values (edge case)
    - _Requirements: 2.6_

- [x] 4. Implement feature engineering and tag creation
  - [x] 4.1 Create feature engineering module
    - Implement `remove_spaces_in_names()` for name normalization
    - Implement `normalize_text()` for lowercase conversion
    - Implement `create_tags()` to combine all metadata
    - Implement `build_tags_column()` to add tags to DataFrame
    - _Requirements: 3.1, 3.2, 3.3, 3.4_
  
  - [x] 4.2 Write property test for tag field completeness
    - **Property 3: Tag Field Completeness**
    - **Validates: Requirements 3.1**
  
  - [x] 4.3 Write property test for text normalization
    - **Property 4: Text Normalization Consistency**
    - **Validates: Requirements 3.2, 3.3**
  
  - [x] 4.4 Write property test for universal tag creation
    - **Property 5: Universal Tag Creation**
    - **Validates: Requirements 3.4**
  
  - [x] 4.5 Write unit tests for tag creation
    - Test tag creation with complete metadata
    - Test space removal (example: "Sam Worthington" → "SamWorthington")
    - Test empty metadata handling (edge case)
    - _Requirements: 3.1, 3.2, 3.3_

- [x] 5. Checkpoint - Ensure data processing works end-to-end
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 6. Implement vectorization layer
  - [x] 6.1 Create vectorization module
    - Implement `create_vectorizer()` using CountVectorizer or TfidfVectorizer
    - Implement `fit_transform_tags()` to vectorize all movie tags
    - Configure vectorizer with max_features=5000 and stop_words='english'
    - _Requirements: 4.1, 4.2, 4.3_
  
  - [x] 6.2 Write property test for vector dimensionality consistency
    - **Property 6: Vector Dimensionality Consistency**
    - **Validates: Requirements 4.2**
  
  - [x] 6.3 Write property test for movie-vector mapping preservation
    - **Property 7: Movie-Vector Mapping Preservation**
    - **Validates: Requirements 4.3**
  
  - [x] 6.4 Write unit tests for vectorization
    - Test vectorization with sample tags
    - Test consistent output dimensions
    - _Requirements: 4.1, 4.2_

- [ ] 7. Implement similarity computation
  - [x] 7.1 Create recommendation engine module
    - Implement `compute_similarity_matrix()` using cosine_similarity from sklearn
    - Store similarity matrix for efficient retrieval
    - _Requirements: 5.1, 5.2_
  
  - [x] 7.2 Write property test for cosine similarity range validity
    - **Property 8: Cosine Similarity Range Validity**
    - **Validates: Requirements 5.1**
  
  - [x] 7.3 Write property test for similarity matrix completeness
    - **Property 9: Similarity Matrix Completeness**
    - **Validates: Requirements 5.2**
  
  - [x] 7.4 Write unit tests for similarity computation
    - Test similarity computation with sample vectors
    - Test similarity scores are in valid range
    - _Requirements: 5.1_

- [ ] 8. Implement recommendation generation
  - [x] 8.1 Create recommendation functions
    - Implement `get_movie_index()` to find movie by title
    - Implement `recommend_movies()` to generate top N recommendations
    - Add error handling for invalid movie titles
    - Ensure selected movie is excluded from results
    - Sort recommendations by similarity score (descending)
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 11.1_
  
  - [x] 8.2 Write property test for self-exclusion in recommendations
    - **Property 10: Self-Exclusion in Recommendations**
    - **Validates: Requirements 6.2**
  
  - [x] 8.3 Write property test for recommendation ranking order
    - **Property 11: Recommendation Ranking Order**
    - **Validates: Requirements 6.3**
  
  - [x] 8.4 Write property test for minimum recommendation count
    - **Property 12: Minimum Recommendation Count**
    - **Validates: Requirements 6.4**
  
  - [x] 8.5 Write unit tests for recommendation generation
    - Test recommendations for known movie
    - Test error handling for invalid title
    - Test with small dataset (edge case)
    - _Requirements: 6.1, 11.1_

- [x] 9. Checkpoint - Ensure recommendation engine works correctly
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 10. Implement poster service
  - [x] 10.1 Create poster_service.py module
    - Implement `get_tmdb_poster_url()` to fetch posters from TMDB API
    - Implement `get_placeholder_image()` for fallback
    - Add error handling for network failures and timeouts
    - Use environment variable for TMDB API key
    - _Requirements: 9.1, 9.2, 9.3_
  
  - [x] 10.2 Write property test for poster retrieval attempt
    - **Property 13: Poster Retrieval Attempt**
    - **Validates: Requirements 8.2, 9.1**
  
  - [x] 10.3 Write unit tests for poster service
    - Test poster retrieval with valid movie ID (mock API)
    - Test fallback to placeholder on API failure
    - Test timeout handling (edge case)
    - _Requirements: 9.1, 9.2, 9.3_

- [ ] 11. Implement Streamlit web interface
  - [x] 11.1 Create app.py with Streamlit application
    - Implement `initialize_app()` to load data and compute similarity on startup
    - Use st.cache_data decorator for expensive operations
    - _Requirements: 7.1, 7.2_
  
  - [x] 11.2 Implement movie selection UI
    - Create movie title selectbox with st.selectbox()
    - Add "Get Recommendations" button
    - Provide visual feedback during selection
    - _Requirements: 7.1, 7.2, 7.3_
  
  - [x] 11.3 Implement recommendation display UI
    - Create grid layout using st.columns() for recommendations
    - Display movie titles and posters
    - Handle missing posters gracefully
    - Add loading indicators with st.spinner()
    - _Requirements: 8.1, 8.2, 8.3, 12.3_
  
  - [x] 11.4 Add error handling to UI
    - Display user-friendly error messages with st.error()
    - Handle recommendation engine failures
    - Handle data loading failures
    - _Requirements: 11.1, 11.2, 11.3_
  
  - [x] 11.5 Write unit tests for UI components
    - Test movie selector displays titles
    - Test recommendation display with valid data
    - Test error message display
    - _Requirements: 7.1, 7.2, 8.1_

- [ ] 12. Implement error logging
  - [x] 12.1 Add logging throughout application
    - Configure Python logging module
    - Add error logging to all exception handlers
    - Log important events (data loading, recommendation requests)
    - _Requirements: 11.4_
  
  - [x] 12.2 Write property test for error logging
    - **Property 14: Error Logging**
    - **Validates: Requirements 11.4**

- [ ] 13. Create deployment configuration for Heroku
  - [x] 13.1 Create Heroku deployment files
    - Create Procfile with command: `web: streamlit run app.py --server.port=$PORT`
    - Create setup.sh for Streamlit configuration
    - Create runtime.txt specifying Python version
    - Update requirements.txt with all dependencies
    - _Requirements: 10.1, 10.3_
  
  - [x] 13.2 Write test to verify deployment files exist
    - Test Procfile exists and has correct content
    - Test runtime.txt exists
    - _Requirements: 10.3_

- [ ] 14. Create data download and preprocessing script
  - [x] 14.1 Create data preparation script
    - Create script to download TMDB dataset from Kaggle
    - Add instructions for obtaining Kaggle API credentials
    - Create script to run full preprocessing pipeline
    - Save processed data and similarity matrix to disk
    - _Requirements: 1.1, 1.2_

- [ ] 15. Integration and documentation
  - [x] 15.1 Create README.md with project documentation
    - Add project overview and features
    - Add installation instructions
    - Add usage instructions (local and deployed)
    - Add instructions for obtaining TMDB API key
    - Add instructions for downloading dataset
    - Document environment variables needed
    - _Requirements: All_
  
  - [x] 15.2 Create .env.example file
    - Document required environment variables (TMDB_API_KEY)
    - Provide example values
    - _Requirements: 9.1_
  
  - [x] 15.3 Write integration tests
    - Test end-to-end flow from movie selection to recommendations
    - Test with sample dataset
    - _Requirements: All_

- [x] 16. Final checkpoint - Ensure all tests pass and application runs
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Python is the implementation language for all components
- Use pandas for data manipulation, scikit-learn for vectorization and similarity
- Use Streamlit for web interface (simple and fast to develop)
- Use Hypothesis for property-based testing with minimum 100 iterations per test
- Each property test must include a comment tag referencing the design property
- TMDB API key required for poster retrieval (free tier available)
- Dataset available at: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
- Heroku deployment requires: Procfile, setup.sh, runtime.txt, requirements.txt
- Consider using st.cache_data to cache expensive operations (similarity computation)
