"""Data models for the MCP Movie API"""
from typing import List, Optional
from pydantic import BaseModel
from database import get_connection, get_cursor
from transform import create_embedding_generator


class Movie(BaseModel):
    """Represents a movie with all its attributes"""
    title: str
    release_date: str
    genre_names: List[str]
    overview: str
    score: float
    budget: int
    revenue: int
    country_name: str
    language_name: str
    movie_id: Optional[int] = None
    embedding: Optional[List[float]] = None


def create_movie(
    title: str,
    release_date: str,
    genre_names: List[str],
    overview: str,
    score: float,
    budget: int,
    revenue: int,
    country_name: str,
    language_name: str,
) -> dict:
    """Creates a new movie in the database with vectorized description"""
    embedding_generator = create_embedding_generator()
    embedding = embedding_generator.generate_embedding(overview)

    movie_query = """
        INSERT INTO movies 
        (title, release_date, overview, score, budget, revenue, language_id, country_id, embedding)
        VALUES (%s, %s, %s, %s, %s, %s, 
                (SELECT language_id FROM languages WHERE language_name = %s),
                (SELECT country_id FROM country WHERE country_name = %s),
                %s)
        ON CONFLICT (title) DO NOTHING
        RETURNING movie_id, title, release_date, score
    """

    genre_query = """
        INSERT INTO movie_genres (movie_id, genre_id)
        VALUES (%s, (SELECT genre_id FROM genre WHERE genre_name = %s))
    """

    with get_connection() as conn:
        with get_cursor(conn) as cur:
            cur.execute(
                movie_query,
                (title, release_date, overview, score, budget,
                 revenue, language_name, country_name, embedding),
            )
            new_movie = cur.fetchone()

            if new_movie:
                movie_id = new_movie["movie_id"]
                for genre in genre_names:
                    cur.execute(genre_query, (movie_id, genre))
                conn.commit()
            else:
                conn.rollback()

    return new_movie if new_movie else {}
