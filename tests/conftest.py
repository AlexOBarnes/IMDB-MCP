"""Pytest configuration and fixtures for MCP Movie API tests"""
import pytest
import os
from typing import Generator
import psycopg2
from psycopg2 import extras


def _get_test_db_config() -> dict:
    """Returns test database configuration from secrets or environment"""
    use_secrets = os.getenv("USE_SECRETS", "false").lower() == "true"

    if use_secrets:
        try:
            from utils import SecretsManager
            project_id = os.getenv("GCP_PROJECT_ID")
            secrets = SecretsManager(project_id=project_id)
            config = secrets.get_database_config()
            config["dbname"] = "movies_mcp_test"
            return config
        except Exception:
            pass

    return {
        "dbname": "movies_mcp_test",
        "user": os.getenv("DB_USER", ""),
        "password": os.getenv("DB_PASSWORD", ""),
        "host": os.getenv("DB_HOST", "localhost"),
        "port": os.getenv("DB_PORT", "5432"),
    }


@pytest.fixture
def test_db_config():
    """Configuration for test database"""
    return _get_test_db_config()


@pytest.fixture
def db_connection(test_db_config):
    """Creates a test database connection"""
    try:
        conn = psycopg2.connect(**test_db_config)
        yield conn
        conn.close()
    except psycopg2.Error as e:
        pytest.skip(f"Cannot connect to test database: {e}")


@pytest.fixture
def db_cursor(db_connection):
    """Creates a database cursor with RealDictCursor"""
    cursor = db_connection.cursor(cursor_factory=extras.RealDictCursor)
    yield cursor
    cursor.close()


@pytest.fixture
def sample_movie():
    """Sample movie data for testing"""
    return {
        "title": "The Matrix",
        "release_date": "1999-03-31",
        "genre_names": ["Action", "Sci-Fi"],
        "overview": "A hacker discovers reality is a simulation",
        "score": 8.7,
        "budget": 63000000,
        "revenue": 467222728,
        "country_name": "United States",
        "language_name": "English",
    }


@pytest.fixture
def sample_movies():
    """Sample list of movies for testing"""
    return [
        {
            "title": "The Matrix",
            "release_date": "1999-03-31",
            "genre_names": ["Action", "Sci-Fi"],
            "overview": "A hacker discovers reality is a simulation",
            "score": 8.7,
            "budget": 63000000,
            "revenue": 467222728,
            "country_name": "United States",
            "language_name": "English",
        },
        {
            "title": "Inception",
            "release_date": "2010-07-16",
            "genre_names": ["Action", "Sci-Fi", "Thriller"],
            "overview": "A skilled thief who steals corporate secrets",
            "score": 8.8,
            "budget": 160000000,
            "revenue": 839671654,
            "country_name": "United States",
            "language_name": "English",
        },
    ]


@pytest.fixture
def mock_get_connection(monkeypatch, db_connection):
    """Mock the get_connection function"""
    def mock_conn():
        return db_connection
    return mock_conn
