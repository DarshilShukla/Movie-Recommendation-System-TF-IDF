#!/usr/bin/env python3
"""
Data Preparation Script for Movie Recommendation System

This script downloads the TMDB dataset from Kaggle and runs the full preprocessing pipeline.
It saves the processed data and similarity matrix to disk for use by the application.

Prerequisites:
1. Kaggle API credentials configured (see instructions below)
2. Python dependencies installed (pip install -r requirements.txt)

Instructions for obtaining Kaggle API credentials:
1. Create a Kaggle account at https://www.kaggle.com
2. Go to your account settings: https://www.kaggle.com/settings
3. Scroll to "API" section and click "Create New API Token"
4. This downloads kaggle.json with your credentials
5. Place kaggle.json in ~/.kaggle/ (Linux/Mac) or C:\\Users\\<username>\\.kaggle\\ (Windows)
6. Ensure file permissions: chmod 600 ~/.kaggle/kaggle.json (Linux/Mac)

Usage:
    python prepare_data.py
"""

import os
import sys
import pickle
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_kaggle_credentials():
    """Check if Kaggle API credentials are configured."""
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'
    
    if not kaggle_json.exists():
        logger.error("Kaggle API credentials not found!")
        logger.error("Please follow these steps:")
        logger.error("1. Create a Kaggle account at https://www.kaggle.com")
        logger.error("2. Go to https://www.kaggle.com/settings")
        logger.error("3. Click 'Create New API Token' in the API section")
        logger.error("4. Place the downloaded kaggle.json in ~/.kaggle/")
        logger.error("5. Run: chmod 600 ~/.kaggle/kaggle.json")
        return False
    
    logger.info("✓ Kaggle credentials found")
    return True


def download_dataset():
    """Download TMDB dataset from Kaggle."""
    try:
        import kaggle
        
        logger.info("Downloading TMDB dataset from Kaggle...")
        dataset_name = "tmdb/tmdb-movie-metadata"
        download_path = "./data"
        
        # Create data directory if it doesn't exist
        Path(download_path).mkdir(parents=True, exist_ok=True)
        
        # Download dataset
        kaggle.api.dataset_download_files(
            dataset_name,
            path=download_path,
            unzip=True
        )
        
        logger.info("✓ Dataset downloaded successfully")
        return True
        
    except ImportError:
        logger.error("Kaggle package not installed. Run: pip install kaggle")
        return False
    except Exception as e:
        logger.error(f"Failed to download dataset: {str(e)}")
        return False


def verify_dataset_files():
    """Verify that required dataset files exist."""
    required_files = [
        "data/tmdb_5000_movies.csv",
        "data/tmdb_5000_credits.csv"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        logger.error("Missing required dataset files:")
        for file_path in missing_files:
            logger.error(f"  - {file_path}")
        return False
    
    logger.info("✓ All required dataset files present")
    return True


def run_preprocessing_pipeline():
    """Run the full preprocessing pipeline."""
    try:
        from src.data_processor import load_datasets, extract_metadata, build_tags_column
        from src.vectorizer import create_vectorizer, fit_transform_tags
        from src.recommendation_engine import compute_similarity_matrix
        
        logger.info("Starting preprocessing pipeline...")
        
        # Step 1: Load and merge datasets
        logger.info("Loading datasets...")
        df = load_datasets(
            "data/tmdb_5000_movies.csv",
            "data/tmdb_5000_credits.csv"
        )
        logger.info(f"✓ Loaded {len(df)} movies")
        
        # Step 2: Extract metadata
        logger.info("Extracting metadata...")
        df = extract_metadata(df)
        logger.info("✓ Metadata extracted")
        
        # Step 3: Build tags
        logger.info("Building tags...")
        df = build_tags_column(df)
        logger.info("✓ Tags created")
        
        # Step 4: Vectorize tags
        logger.info("Vectorizing tags...")
        vectorizer = create_vectorizer(max_features=5000)
        vectors = fit_transform_tags(df['tags'], vectorizer)
        logger.info(f"✓ Vectors created (shape: {vectors.shape})")
        
        # Step 5: Compute similarity matrix
        logger.info("Computing similarity matrix...")
        similarity_matrix = compute_similarity_matrix(vectors)
        logger.info(f"✓ Similarity matrix computed (shape: {similarity_matrix.shape})")
        
        return df, similarity_matrix, vectorizer
        
    except Exception as e:
        logger.error(f"Preprocessing pipeline failed: {str(e)}")
        raise


def save_processed_data(df, similarity_matrix, vectorizer):
    """Save processed data and similarity matrix to disk."""
    try:
        output_dir = Path("data/processed")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save processed DataFrame
        logger.info("Saving processed data...")
        df.to_pickle("data/processed/movies_processed.pkl")
        logger.info("✓ Saved movies_processed.pkl")
        
        # Save similarity matrix
        logger.info("Saving similarity matrix...")
        with open("data/processed/similarity_matrix.pkl", "wb") as f:
            pickle.dump(similarity_matrix, f)
        logger.info("✓ Saved similarity_matrix.pkl")
        
        # Save vectorizer
        logger.info("Saving vectorizer...")
        with open("data/processed/vectorizer.pkl", "wb") as f:
            pickle.dump(vectorizer, f)
        logger.info("✓ Saved vectorizer.pkl")
        
        logger.info(f"\nProcessed data saved to {output_dir}/")
        return True
        
    except Exception as e:
        logger.error(f"Failed to save processed data: {str(e)}")
        return False


def main():
    """Main execution function."""
    logger.info("=" * 60)
    logger.info("TMDB Movie Recommendation System - Data Preparation")
    logger.info("=" * 60)
    
    # Step 1: Check Kaggle credentials
    if not check_kaggle_credentials():
        sys.exit(1)
    
    # Step 2: Download dataset (if not already present)
    if not verify_dataset_files():
        logger.info("\nDataset files not found. Downloading from Kaggle...")
        if not download_dataset():
            sys.exit(1)
        
        # Verify again after download
        if not verify_dataset_files():
            logger.error("Dataset download completed but files still missing")
            sys.exit(1)
    else:
        logger.info("Dataset files already present, skipping download")
    
    # Step 3: Run preprocessing pipeline
    try:
        df, similarity_matrix, vectorizer = run_preprocessing_pipeline()
    except Exception as e:
        logger.error(f"\nPreprocessing failed: {str(e)}")
        sys.exit(1)
    
    # Step 4: Save processed data
    if not save_processed_data(df, similarity_matrix, vectorizer):
        sys.exit(1)
    
    logger.info("\n" + "=" * 60)
    logger.info("Data preparation completed successfully!")
    logger.info("=" * 60)
    logger.info("\nYou can now run the application with: streamlit run app.py")


if __name__ == "__main__":
    main()
