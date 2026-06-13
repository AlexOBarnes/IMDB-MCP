"""Tests for database operations in MCP Movie API"""
import pytest
from unittest.mock import patch, MagicMock
from extract import (
    get_connection,
    get_cursor,
    get_all_movies,
    get_movie_by_id,
    get_movies_by_genre,
    get_movies_by_country,
    get_movies_by_title,
    get_movie_count,
    create_movie,
    get_genres,
    get_countries,
)


class TestDatabaseConnection:
    """Tests for database connection functions"""

    def test_get_connection_returns_connection(self):
        """Test that get_connection returns a valid connection object"""
        conn = get_connection()
        assert conn is not None
        assert conn.closed == 0  # 0 means connection is open
        conn.close()

    def test_get_cursor_returns_cursor(self, db_connection):
        """Test that get_cursor returns a valid cursor"""
        cursor = get_cursor(db_connection)
        assert cursor is not None
        cursor.close()


class TestGetAllMovies:
    """Tests for get_all_movies function"""

    @patch("database.get_connection")
    def test_get_all_movies_returns_list(self, mock_connection, sample_movies):
        """Test that get_all_movies returns a list"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = sample_movies
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_all_movies()
        assert isinstance(result, list)
        assert len(result) > 0

    @patch("database.get_connection")
    def test_get_all_movies_empty(self, mock_connection):
        """Test that get_all_movies handles empty result"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = []
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_all_movies()
        assert isinstance(result, list)
        assert len(result) == 0


class TestGetMovieById:
    """Tests for get_movie_by_id function"""

    @patch("database.get_connection")
    def test_get_movie_by_id_returns_movie(self, mock_connection, sample_movie):
        """Test that get_movie_by_id returns a movie dict"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = sample_movie
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_movie_by_id(1)
        assert isinstance(result, dict)
        assert result["title"] == "The Matrix"

    @patch("database.get_connection")
    def test_get_movie_by_id_not_found(self, mock_connection):
        """Test that get_movie_by_id returns None when movie not found"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = None
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_movie_by_id(99999)
        assert result is None


class TestGetMoviesByGenre:
    """Tests for get_movies_by_genre function"""

    @patch("database.get_connection")
    def test_get_movies_by_genre_returns_list(self, mock_connection, sample_movies):
        """Test that get_movies_by_genre returns a list of movies"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = sample_movies
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_movies_by_genre("Action")
        assert isinstance(result, list)
        assert len(result) > 0

    @patch("database.get_connection")
    def test_get_movies_by_genre_empty(self, mock_connection):
        """Test that get_movies_by_genre handles empty result"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = []
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_movies_by_genre("NonexistentGenre")
        assert isinstance(result, list)
        assert len(result) == 0


class TestGetMoviesByCountry:
    """Tests for get_movies_by_country function"""

    @patch("database.get_connection")
    def test_get_movies_by_country_returns_list(self, mock_connection, sample_movies):
        """Test that get_movies_by_country returns a list of movies"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = sample_movies
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_movies_by_country("United States")
        assert isinstance(result, list)
        assert len(result) > 0


class TestGetMoviesByTitle:
    """Tests for get_movies_by_title function"""

    @patch("database.get_connection")
    def test_get_movies_by_title_returns_list(self, mock_connection, sample_movies):
        """Test that get_movies_by_title returns matching movies"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = sample_movies[:1]
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_movies_by_title("Matrix")
        assert isinstance(result, list)


class TestGetMovieCount:
    """Tests for get_movie_count function"""

    @patch("database.get_connection")
    def test_get_movie_count_returns_int(self, mock_connection):
        """Test that get_movie_count returns an integer"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"count": 100}
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_movie_count()
        assert isinstance(result, int)
        assert result == 100


class TestCreateMovie:
    """Tests for create_movie function"""

    @patch("models.create_embedding_generator")
    @patch("models.get_connection")
    def test_create_movie_returns_movie(self, mock_connection, mock_embedding_gen, sample_movie):
        """Test that create_movie returns the created movie"""
        mock_embedding_inst = MagicMock()
        mock_embedding_inst.generate_embedding.return_value = [0.1] * 512
        mock_embedding_gen.return_value = mock_embedding_inst

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"movie_id": 1}
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = create_movie(**sample_movie)
        assert isinstance(result, dict)


class TestGetGenres:
    """Tests for get_genres function"""

    @patch("database.get_connection")
    def test_get_genres_returns_list(self, mock_connection):
        """Test that get_genres returns a list of genre dicts"""
        genres_data = [{"genre_id": 1, "genre_name": "Action"}]
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = genres_data
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_genres()
        assert isinstance(result, list)
        assert len(result) > 0


class TestGetCountries:
    """Tests for get_countries function"""

    @patch("database.get_connection")
    def test_get_countries_returns_list(self, mock_connection):
        """Test that get_countries returns a list of country dicts"""
        countries_data = [{"country_id": 1, "country_name": "United States"}]
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = countries_data
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connection.return_value.__enter__.return_value = mock_conn

        result = get_countries()
        assert isinstance(result, list)
        assert len(result) > 0
