"""
Property-based tests for error logging.

This module contains property-based tests using Hypothesis to validate
that error conditions are properly logged throughout the application.
"""

import logging
import tempfile
import os
import pandas as pd
from hypothesis import given, settings, strategies as st, HealthCheck
from src.logging_config import setup_logging
from src.data_processor import load_datasets, extract_metadata
from src.recommendation_engine import get_movie_index, recommend_movies
from src.poster_service import get_tmdb_poster_url
from src.vectorizer import fit_transform_tags, create_vectorizer
import pytest


# Feature: movie-recommendation-system, Property 14: Error logging
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    error_type=st.sampled_from([
        'missing_file',
        'invalid_movie_title',
        'missing_api_key',
        'invalid_json'
    ])
)
def test_property_error_logging(error_type, caplog):
    """
    Property 14: Error Logging
    
    **Validates: Requirements 11.4**
    
    For any error condition encountered during system operation, an error log 
    entry should be created with relevant diagnostic information.
    
    This test verifies that:
    1. Errors are logged when they occur
    2. Log entries contain relevant diagnostic information
    3. Error logging is consistent across different error types
    4. All exception handlers create log entries
    """
    # Clear any existing log records
    caplog.clear()
    
    # Set caplog to capture all levels
    with caplog.at_level(logging.DEBUG):
        # Trigger different error conditions based on error_type
        error_occurred = False
        
        try:
            if error_type == 'missing_file':
                # Test: Missing dataset file should log error
                load_datasets('nonexistent_movies.csv', 'nonexistent_credits.csv')
            
            elif error_type == 'invalid_movie_title':
                # Test: Invalid movie title should log error
                # Create a minimal valid DataFrame
                df = pd.DataFrame({
                    'movie_id': [1, 2, 3],
                    'title': ['Movie A', 'Movie B', 'Movie C']
                })
                get_movie_index('Nonexistent Movie XYZ', df)
            
            elif error_type == 'missing_api_key':
                # Test: Missing API key should log error
                # Temporarily remove API key from environment
                old_key = os.environ.pop('TMDB_API_KEY', None)
                try:
                    get_tmdb_poster_url(12345, api_key=None)
                finally:
                    if old_key:
                        os.environ['TMDB_API_KEY'] = old_key
            
            elif error_type == 'invalid_json':
                # Test: Invalid JSON parsing should log warning
                from src.data_processor import safe_parse_json
                # This should log a warning and return default value
                result = safe_parse_json('invalid json {{{', default=[])
                # Verify it returned the default
                assert result == []
                # Mark as handled since this doesn't raise an exception
                error_occurred = True
        
        except (FileNotFoundError, ValueError, Exception) as e:
            # Error occurred as expected
            error_occurred = True
        
        # Property verification: Error should have been logged
        assert error_occurred, f"Expected error to occur for {error_type}"
        
        # Verify that error was logged
        assert len(caplog.records) > 0, (
            f"Expected log entry for {error_type}, but no logs found"
        )
        
        # Verify log contains relevant diagnostic information
        log_messages = [record.message for record in caplog.records]
        
        # Check for relevant keywords based on error type
        if error_type == 'missing_file':
            assert any('not found' in msg.lower() or 'file' in msg.lower() 
                      for msg in log_messages), (
                f"Log should contain file-related error information. Got: {log_messages}"
            )
        
        elif error_type == 'invalid_movie_title':
            assert any('not found' in msg.lower() or 'movie' in msg.lower() 
                      for msg in log_messages), (
                f"Log should contain movie-related error information. Got: {log_messages}"
            )
        
        elif error_type == 'missing_api_key':
            assert any('api' in msg.lower() or 'key' in msg.lower() 
                      for msg in log_messages), (
                f"Log should contain API key error information. Got: {log_messages}"
            )
        
        elif error_type == 'invalid_json':
            assert any('json' in msg.lower() for msg in log_messages), (
                f"Log should contain JSON parsing error information. Got: {log_messages}"
            )


# Additional test: Verify logging configuration
def test_logging_configuration():
    """
    Test that logging is properly configured with file and console handlers.
    
    This test verifies:
    1. Logging configuration creates log directory
    2. Log file is created
    3. Both file and console handlers are configured
    4. Log format includes timestamp, logger name, level, and message
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Change to temp directory for this test
        original_dir = os.getcwd()
        os.chdir(tmpdir)
        
        try:
            # Setup logging
            logger = setup_logging(log_level=logging.INFO, log_file='test_app.log')
            
            # Verify logs directory was created
            assert os.path.exists('logs'), "Logs directory should be created"
            
            # Verify log file was created
            log_path = os.path.join('logs', 'test_app.log')
            
            # Write a test log message
            test_logger = logging.getLogger('test_module')
            test_logger.info("Test log message")
            
            # Flush and close all handlers to release file locks
            root_logger = logging.getLogger()
            for handler in root_logger.handlers[:]:
                handler.flush()
                handler.close()
                root_logger.removeHandler(handler)
            
            # Verify log file exists and contains the message
            assert os.path.exists(log_path), f"Log file should be created at {log_path}"
            
            # Read log file and verify content
            with open(log_path, 'r') as f:
                log_content = f.read()
                assert 'Test log message' in log_content, (
                    "Log file should contain the test message"
                )
                # Verify log format includes timestamp and level
                assert 'INFO' in log_content, "Log should include level"
                assert 'test_module' in log_content, "Log should include logger name"
        
        finally:
            # Restore original directory
            os.chdir(original_dir)


# Test: Verify error logging in data processor
def test_data_processor_error_logging(caplog):
    """
    Test that data processor logs errors appropriately.
    """
    caplog.set_level(logging.ERROR)
    
    # Test missing file error logging
    with pytest.raises(FileNotFoundError):
        load_datasets('missing_movies.csv', 'missing_credits.csv')
    
    # Verify error was logged
    assert len(caplog.records) > 0, "Error should be logged"
    assert any('not found' in record.message.lower() for record in caplog.records), (
        "Error message should indicate file not found"
    )


# Test: Verify error logging in recommendation engine
def test_recommendation_engine_error_logging(caplog):
    """
    Test that recommendation engine logs errors appropriately.
    """
    caplog.set_level(logging.ERROR)
    
    # Create a test DataFrame
    df = pd.DataFrame({
        'movie_id': [1, 2, 3],
        'title': ['Movie A', 'Movie B', 'Movie C']
    })
    
    # Test invalid movie title error logging
    with pytest.raises(ValueError):
        get_movie_index('Invalid Movie', df)
    
    # Verify error was logged
    assert len(caplog.records) > 0, "Error should be logged"
    assert any('not found' in record.message.lower() for record in caplog.records), (
        "Error message should indicate movie not found"
    )


# Test: Verify error logging in poster service
def test_poster_service_error_logging(caplog):
    """
    Test that poster service logs errors appropriately.
    """
    caplog.set_level(logging.ERROR)
    
    # Test missing API key error logging
    old_key = os.environ.pop('TMDB_API_KEY', None)
    try:
        with pytest.raises(ValueError):
            get_tmdb_poster_url(12345, api_key=None)
        
        # Verify error was logged
        assert len(caplog.records) > 0, "Error should be logged"
        assert any('api' in record.message.lower() or 'key' in record.message.lower() 
                  for record in caplog.records), (
            "Error message should indicate API key issue"
        )
    finally:
        if old_key:
            os.environ['TMDB_API_KEY'] = old_key
