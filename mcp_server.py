"""MCP Server for the Movie API using fastmcp"""
import json
from typing import Optional
from fastmcp import FastMCP
from extract import (
    get_all_movies,
    get_movie_by_id,
    get_movies_by_genre,
    get_movies_by_country,
    get_movies_by_title,
    get_movie_count,
    get_genres,
    get_countries,
    get_languages,
)
from load import create_vector_store


mcp = FastMCP("movie-api")


def format_movie(movie: dict) -> str:
    if not movie:
        return "No movie data available"
    return json.dumps(movie, indent=2)


def format_movies_list(movies: list, limit: int = 10) -> str:
    if not movies:
        return json.dumps({"message": "No movies found", "count": 0})
    movies_to_show = movies[:limit]
    return json.dumps({
        "total_count": len(movies),
        "showing": len(movies_to_show),
        "movies": movies_to_show
    }, indent=2)


@mcp.tool()
def get_movies_tool(limit: int = 20, query: str = None) -> str:
    """
    Retrieve movies from the database with optional search by name.

    Args:
        limit: Maximum number of movies to return (default: 20, max: 100)
        query: Optional search query to match against movie titles

    Returns:
        Formatted string containing movie information
    """
    if limit < 1 or limit > 100:
        limit = min(100, max(1, limit))

    if query and query.strip():
        movies = get_movies_by_title(query, limit=limit)
    else:
        movies = get_all_movies(limit=limit)

    return format_movies_list(movies, limit=10)


@mcp.tool()
def get_movie_info_tool(movie_id: int) -> str:
    """
    Get detailed information about a specific movie by ID.

    Args:
        movie_id: The unique identifier of the movie

    Returns:
        Formatted string containing detailed movie information
    """
    if not isinstance(movie_id, int) or movie_id < 1:
        return "Error: Invalid movie ID. Must be a positive integer."

    movie = get_movie_by_id(movie_id)

    if not movie:
        return f"No movie found with ID {movie_id}"

    return format_movie(movie)


@mcp.tool()
def get_movies_by_genre_tool(genre: str, limit: int = 20) -> str:
    """
    Get all movies that belong to a specific genre.

    Args:
        genre: The name of the genre (e.g., "Action", "Comedy", "Drama")
        limit: Maximum number of movies to return (default: 20)

    Returns:
        Formatted string containing movies in the specified genre
    """
    if not genre or not genre.strip():
        return "Error: Genre name cannot be empty"

    movies = get_movies_by_genre(genre, limit=limit)
    return format_movies_list(movies, limit=10)


@mcp.tool()
def get_movies_by_country_tool(country: str, limit: int = 20) -> str:
    """
    Get all movies from a specific country.

    Args:
        country: The name of the country (e.g., "United States", "Japan")
        limit: Maximum number of movies to return (default: 20)

    Returns:
        Formatted string containing movies from the specified country
    """
    if not country or not country.strip():
        return "Error: Country name cannot be empty"

    movies = get_movies_by_country(country, limit=limit)
    return format_movies_list(movies, limit=10)


@mcp.tool()
def search_movies_tool(query: str, limit: int = 20) -> str:
    """
    Search for movies by title (case-insensitive).

    Args:
        query: The search query to match against movie titles
        limit: Maximum number of results to return (default: 20)

    Returns:
        Formatted string containing search results
    """
    if not query or not query.strip():
        return "Error: Search query cannot be empty"

    movies = get_movies_by_title(query, limit=limit)
    return format_movies_list(movies, limit=10)


@mcp.tool()
def get_movie_stats_tool() -> str:
    """
    Get statistics about the movie database.

    Returns:
        Formatted string containing database statistics
    """
    total_movies = get_movie_count()
    genres = get_genres()
    countries = get_countries()
    languages = get_languages()

    stats = f"""
Movie Database Statistics:
==========================
Total Movies: {total_movies}
Total Genres: {len(genres)}
Total Countries: {len(countries)}
Total Languages: {len(languages)}

Top Genres: {", ".join([g['genre_name'] for g in genres[:5]])}
Top Countries: {", ".join([c['country_name'] for c in countries[:5]])}
"""

    return stats


@mcp.tool()
def get_genres_tool() -> str:
    """
    Get all available movie genres.

    Returns:
        Formatted string containing list of all genres
    """
    genres = get_genres()

    if not genres:
        return "No genres found"

    genre_list = ", ".join([g["genre_name"] for g in genres])
    return f"Available genres ({len(genres)}): {genre_list}"


@mcp.tool()
def get_countries_tool() -> str:
    """
    Get all countries with movies in the database.

    Returns:
        Formatted string containing list of all countries
    """
    countries = get_countries()

    if not countries:
        return "No countries found"

    country_list = ", ".join([c["country_name"] for c in countries])
    return f"Countries with movies ({len(countries)}): {country_list}"


@mcp.tool()
def get_top_rated_movies_tool(limit: int = 10) -> str:
    """
    Get the highest-rated movies in the database.

    Args:
        limit: Number of top-rated movies to return (default: 10)

    Returns:
        Formatted string containing top-rated movies
    """
    if limit < 1 or limit > 50:
        limit = min(50, max(1, limit))
    movies = get_all_movies(limit=100)
    top_movies = sorted(movies, key=lambda x: x.get(
        "score", 0), reverse=True)[:limit]

    if not top_movies:
        return "No movies found"

    formatted = f"Top {limit} Highest-Rated Movies:\n\n"
    for i, movie in enumerate(top_movies, 1):
        formatted += f"{i}. {movie.get('title', 'Unknown')} - Score: {movie.get('score', 'N/A')}/10\n"

    return formatted


@mcp.tool()
def semantic_search_tool(query: str, limit: int = 10) -> str:
    """
    Search for movies using semantic similarity on descriptions.

    Args:
        query: The search query describing the movie you're looking for
        limit: Maximum number of results to return (default: 10)

    Returns:
        Formatted string containing semantically similar movies
    """
    if not query or not query.strip():
        return "Error: Search query cannot be empty"

    vector_store = create_vector_store()
    movies = vector_store.semantic_search(query, limit=limit)

    if not movies:
        return f"No movies found matching query: {query}"

    formatted = f"Found {len(movies)} semantically similar movies:\n\n"
    for i, movie in enumerate(movies, 1):
        similarity = movie.get("similarity", 0)
        formatted += f"{i}. {movie.get('title', 'Unknown')} ({movie.get('release_date', 'N/A')}) - Similarity: {similarity:.2%}\n"
        formatted += f"   Overview: {movie.get('overview', 'N/A')[:100]}...\n\n"

    return formatted


@mcp.tool()
def get_similar_movies_tool(movie_id: int, limit: int = 10) -> str:
    """
    Get movies similar to a specific movie using vector similarity.

    Args:
        movie_id: The ID of the reference movie
        limit: Maximum number of similar movies to return (default: 10)

    Returns:
        Formatted string containing similar movies
    """
    if not isinstance(movie_id, int) or movie_id < 1:
        return "Error: Invalid movie ID. Must be a positive integer."
    ref_movie = get_movie_by_id(movie_id)
    if not ref_movie:
        return f"No movie found with ID {movie_id}"

    vector_store = create_vector_store()
    similar_movies = vector_store.get_similar_movies(movie_id, limit=limit)

    if not similar_movies:
        return f"No similar movies found for '{ref_movie.get('title', 'Unknown')}'"

    formatted = f"Movies similar to '{ref_movie.get('title', 'Unknown')}':\n\n"
    for i, movie in enumerate(similar_movies, 1):
        similarity = movie.get("similarity", 0)
        formatted += f"{i}. {movie.get('title', 'Unknown')} ({movie.get('release_date', 'N/A')}) - Similarity: {similarity:.2%}\n"

    return formatted


@mcp.tool()
def hybrid_search_tool(query: str, semantic_weight: float = 0.7, limit: int = 10) -> str:
    """
    Search for movies using hybrid search combining semantic and keyword matching.

    Args:
        query: The search query
        semantic_weight: Weight for semantic similarity (0-1, default: 0.7)
        limit: Maximum number of results to return (default: 10)

    Returns:
        Formatted string containing search results
    """
    if not query or not query.strip():
        return "Error: Search query cannot be empty"

    if semantic_weight < 0 or semantic_weight > 1:
        semantic_weight = 0.7

    vector_store = create_vector_store()
    movies = vector_store.hybrid_search(
        query, semantic_weight=semantic_weight, limit=limit)

    if not movies:
        return f"No movies found for hybrid search: {query}"

    formatted = f"Hybrid search results for '{query}':\n\n"
    for i, movie in enumerate(movies, 1):
        hybrid_score = movie.get("hybrid_score", 0)
        semantic_score = movie.get("semantic_score", 0)
        formatted += f"{i}. {movie.get('title', 'Unknown')} ({movie.get('release_date', 'N/A')})\n"
        formatted += f"   Hybrid Score: {hybrid_score:.2%} | Semantic: {semantic_score:.2%}\n"

    return formatted


@mcp.tool()
def get_movie_by_id_tool(movie_id: int) -> str:
    """
    Get detailed information about a movie by its ID.

    Args:
        movie_id: The unique identifier of the movie

    Returns:
        Formatted string containing detailed movie information
    """
    if not isinstance(movie_id, int) or movie_id < 1:
        return "Error: Invalid movie ID. Must be a positive integer."

    vector_store = create_vector_store()
    movie = vector_store.get_movie_by_id(movie_id)

    if not movie:
        return f"No movie found with ID {movie_id}"

    return format_movie(movie)


def run():
    mcp.run()


if __name__ == "__main__":
    run()
