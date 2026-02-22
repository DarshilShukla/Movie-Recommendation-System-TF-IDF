"""
Tests for Heroku deployment configuration files.

This module tests that all required deployment files exist and have
the correct content for Heroku deployment.

Validates: Requirement 10.3
"""

import os
import pytest


def test_procfile_exists():
    """Test that Procfile exists in the project root."""
    assert os.path.exists('Procfile'), "Procfile not found in project root"


def test_procfile_content():
    """Test that Procfile has correct Streamlit command."""
    with open('Procfile', 'r') as f:
        content = f.read().strip()
    
    expected = "web: streamlit run app.py --server.port=$PORT"
    assert content == expected, f"Procfile content incorrect. Expected: '{expected}', Got: '{content}'"


def test_runtime_txt_exists():
    """Test that runtime.txt exists in the project root."""
    assert os.path.exists('runtime.txt'), "runtime.txt not found in project root"


def test_runtime_txt_content():
    """Test that runtime.txt specifies a valid Python version."""
    with open('runtime.txt', 'r') as f:
        content = f.read().strip()
    
    # Check that it starts with 'python-' and has a version number
    assert content.startswith('python-'), "runtime.txt should start with 'python-'"
    
    # Extract version and verify format (e.g., python-3.11.9)
    version_part = content.replace('python-', '')
    version_components = version_part.split('.')
    
    assert len(version_components) >= 2, "Python version should have at least major.minor format"
    assert all(component.isdigit() for component in version_components), "Version components should be numeric"


def test_setup_sh_exists():
    """Test that setup.sh exists in the project root."""
    assert os.path.exists('setup.sh'), "setup.sh not found in project root"


def test_setup_sh_content():
    """Test that setup.sh contains Streamlit configuration."""
    with open('setup.sh', 'r') as f:
        content = f.read()
    
    # Check for key configuration elements
    assert 'mkdir -p ~/.streamlit/' in content, "setup.sh should create .streamlit directory"
    assert '[server]' in content, "setup.sh should contain [server] section"
    assert 'headless = true' in content, "setup.sh should set headless = true"
    assert 'port = $PORT' in content, "setup.sh should set port = $PORT"
    assert 'enableCORS = false' in content, "setup.sh should set enableCORS = false"


def test_requirements_txt_exists():
    """Test that requirements.txt exists in the project root."""
    assert os.path.exists('requirements.txt'), "requirements.txt not found in project root"


def test_requirements_txt_has_dependencies():
    """Test that requirements.txt contains necessary dependencies."""
    with open('requirements.txt', 'r') as f:
        content = f.read()
    
    required_packages = ['pandas', 'numpy', 'scikit-learn', 'streamlit', 'requests']
    
    for package in required_packages:
        assert package in content, f"requirements.txt should contain '{package}'"
