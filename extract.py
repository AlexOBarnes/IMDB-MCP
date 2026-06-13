"""Extract module for reading data from the database"""
import os
from typing import Optional, List
import psycopg2
from psycopg2 import extras, sql
from psycopg2.extensions import connection, cursor
from utils import SecretsManager
from models import create_movie


_secrets_manager = None


def _get_secrets_manager() -> SecretsManager:
    """Returns or initializes the secrets manager singleton"""
    global _secrets_manager
    if _secrets_manager is None:
        project_id = os.getenv("GCP_PROJECT_ID")
        _secrets_manager = SecretsManager(project_id=project_id)
    return _secrets_manager


def get_connection() -> connection:
    """Returns a PostgreSQL database connection"""
    secrets = _get_secrets_manager()
    db_config = secrets.get_database_config()
    return psycopg2.connect(**db_config)


def get_cursor(conn: connection) -> cursor:
    """Returns cursor with RealDictCursor factory"""
    return conn.cursor(cursor_factory=extras.RealDictCursor)


def get_all_movies(limit: int = 50, offset: int = 0) -> List[dict]:
    """Returns paginated list of all movies from database"""
    query = """
        SELECT m.movie_id, m.title, m.release_date, m.score, 
               m.overview, m.budget, m.revenue,
               l.language_name, c.country_name,
               array_agg(g.genre_name) as genre_names
        FROM movies m
        LEFT JOIN languages l ON m.language_id = l.language_id
        LEFT JOIN country c ON m.country_id = c.country_id
        LEFT JOIN movie_genres mg ON m.movie_id = mg.movie_id
        LEFT JOIN genre g ON mg.genre_id = g.genre_id
        GROUP BY m.movie_id, l.language_name, c.country_name
        ORDER BY m.movie_id
        LIMIT %s OFFSET %s
    """

    with get_connection() as conn:
        with get_cursor(conn) as cur:
            cur.execute(query, (limit, offset))
            movies = list(cur.fetchall())

    return movies


def get_movie_by_id(movie_id: int) -> Optional[dict]:
    """Returns movie dict by ID or None if not found"""
    query = """
        SELECT m.movie_id, m.title, m.release_date, m.score, 
               m.overview, m.budget, m.revenue,
               l.language_name, c.country_name,
               array_agg(g.genre_name) as genre_names
        FROM movies m
        LEFT JOIN languages l ON m.language_id = l.language_id
        LEFT JOIN country c ON m.country_id = c.country_id
        LEFT JOIN movie_genres mg ON m.movie_id = mg.movie_id
        LEFT JOIN genre g ON mg.genre_id = g.genre_id
        WHERE m.movie_id = %s
        GROUP BY m.movie_id, l.language_name, c.country_name
    """

    with get_connection() as conn:
        with get_cursor(conn) as cur:
            cur.execute(query, (movie_id,))
            movie = cur.fetchone()

    return movie


def get_movies_by_genre(genre_name: str, limit: int = 50) -> List[dict]:
    """Returns list of movies matching specified genre"""
    query = """
        SELECT m.movie_id, m.title, m.release_date, m.score, 
               m.overview, m.budget, m.revenue,
               l.language_name, c.country_name,
               array_agg(g.genre_name) as genre_names
        FROM movies m
        LEFT JOIN languages l ON m.language_id = l.language_id
        LEFT JOIN country c ON m.country_id = c.country_id
        LEFT JOIN movie_genres mg ON m.movie_id = mg.movie_id
        LEFT JOIN genre g ON mg.genre_id = g.genre_id
        WHERE g.genre_name = %s
        GROUP BY m.movie_id, l.language_name, c.country_name
        ORDER BY m.title
        LIMIT %s
    """

    with get_connection() as conn:
        with get_cursor(conn) as cur:
            cur.execute(query, (genre_name, limit))
            movies = list(cur.fetchall())

    return movies


def get_movies_by_country(country_name: str, limit: int = 50) -> List[dict]:
    """Returns list of movies from specified country"""
    query = """
        SELECT m.movie_id, m.title, m.release_date, m.score, 
               m.overview, m.budget, m.revenue,
               l.language_name, c.country_name,
               array_agg(g.genre_name) as genre_names
        FROM movies m
        LEFT JOIN languages l ON m.language_id = l.language_id
        LEFT JOIN country c ON m.country_id = c.country_id
        LEFT JOIN movie_genres mg ON m.movie_id = mg.movie_id
        LEFT JOIN genre g ON mg.genre_id = g.genre_id
        WHERE c.country_name = %s
        GROUP BY m.movie_id, l.language_name, c.country_name
        ORDER BY m.title
        LIMIT %s
    """

    with get_connection() as conn:
        with get_cursor(conn) as cur:
            cur.execute(query, (country_name, limit))
            movies = list(cur.fetchall())

    return movies


def get_movies_by_title(title_search: str, limit: int = 50) -> List[dict]:
    """Returns list of movies matching title search (case-insensitive)"""
    query = """
        SELECT m.movie_id, m.title, m.release_date, m.score, 
               m.overview, m.budget, m.revenue,
               l.language_name, c.country_name,
               array_agg(g.genre_name) as genre_names
        FROM movies m
        LEFT JOIN languages l ON m.language_id = l.language_id
        LEFT JOIN country c ON m.country_id = c.country_id
        LEFT JOIN movie_genres mg ON m.movie_id = mg.movie_id
        LEFT JOIN genre g ON mg.genre_id = g.genre_id
        WHERE m.title ILIKE %s
        GROUP BY m.movie_id, l.language_name, c.country_name
        ORDER BY m.title
        LIMIT %s
    """

    with get_connection() as conn:
        with get_cursor(conn) as cur:
            cur.execute(query, (f"%{title_search}%", limit))
            movies = list(cur.fetchall())

    return movies


def get_movie_count() -> int:
    """Returns total count of movies in database"""
    query = "SELECT COUNT(*) as count FROM movies"

    with get_connection() as conn:
        with get_cursor(conn) as cur:
            cur.execute(query)
            result = cur.fetchone()

    return result["count"] if result else 0


def get_genres() -> List[dict]:
    """Returns list of all genres from database"""
    query = "SELECT genre_id, genre_name FROM genre ORDER BY genre_name"

    with get_connection() as conn:
        with get_cursor(conn) as cur:
            cur.execute(query)
            genres = list(cur.fetchall())

    return genres


def get_countries() -> List[dict]:
    """Returns list of all countries from database"""
    query = "SELECT country_id, country_name FROM country ORDER BY country_name"

    with get_connection() as conn:
        with get_cursor(conn) as cur:
            cur.execute(query)
            countries = list(cur.fetchall())

    return countries


def get_languages() -> List[dict]:
    """Returns list of all languages from database"""
    query = "SELECT language_id, language_name FROM languages ORDER BY language_name"

    with get_connection() as conn:
        with get_cursor(conn) as cur:
            cur.execute(query)
            languages = list(cur.fetchall())

    return languages
