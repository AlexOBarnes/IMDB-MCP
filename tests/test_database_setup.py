"""Tests for database setup and seeding operations"""
import pytest
from unittest.mock import patch, MagicMock, mock_open
from setup import DatabaseManager


class TestDatabaseManager:
    """Tests for DatabaseManager class"""

    @pytest.fixture
    def manager(self):
        """Create a DatabaseManager instance for testing"""
        return DatabaseManager(admin_user="postgres", admin_password="")

    def test_init(self, manager):
        """Test DatabaseManager initialization"""
        assert manager.admin_user == "postgres"
        assert manager.db_name == "movies_mcp"
        assert manager.host == "localhost"

    @patch("database_setup.psycopg2.connect")
    def test_get_admin_connection(self, mock_connect, manager):
        """Test getting admin connection"""
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        conn = manager.get_admin_connection()
        assert conn is not None
        mock_connect.assert_called_once()

    @patch("database_setup.psycopg2.connect")
    def test_get_db_connection(self, mock_connect, manager):
        """Test getting database connection"""
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        conn = manager.get_db_connection()
        assert conn is not None

    @patch("database_setup.psycopg2.connect")
    def test_create_database_already_exists(self, mock_connect, manager):
        """Test creating database when it already exists"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = (1,)
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        manager.create_database()
        # Should not raise an error

    @patch("database_setup.psycopg2.connect")
    def test_create_tables(self, mock_connect, manager):
        """Test creating database tables"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        manager.create_tables()

        # Verify execute was called
        assert mock_cursor.execute.call_count > 0

    def test_load_csv_data(self, manager):
        """Test loading CSV data"""
        csv_content = """names,date_x,genre,score,overview,budget_x,revenue,orig_lang,country
The Matrix,1999-03-31,Action, Sci-Fi,8.7,A hacker discovers reality is a simulation,63000000,467222728,English,United States
Inception,2010-07-16,Action, Sci-Fi, Thriller,8.8,A skilled thief who steals corporate secrets,160000000,839671654,English,United States"""

        with patch("builtins.open", mock_open(read_data=csv_content)):
            movies = manager.load_csv_data("imdb_movies.csv")
            assert len(movies) == 2
            assert movies[0]["names"] == "The Matrix"

    def test_load_csv_data_file_not_found(self, manager):
        """Test loading CSV when file doesn't exist"""
        with pytest.raises(FileNotFoundError):
            manager.load_csv_data("nonexistent.csv")

    @patch("database_setup.psycopg2.connect")
    def test_insert_genres(self, mock_connect, manager):
        """Test inserting genres"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        genres = {"Action", "Comedy", "Drama"}
        manager.insert_genres(mock_conn, genres)

        # Should call execute for each genre
        assert mock_cursor.execute.call_count == 3
        mock_conn.commit.assert_called()

    @patch("database_setup.psycopg2.connect")
    def test_insert_countries(self, mock_connect, manager):
        """Test inserting countries"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        countries = {"United States", "United Kingdom"}
        manager.insert_countries(mock_conn, countries)

        assert mock_cursor.execute.call_count == 2
        mock_conn.commit.assert_called()

    @patch("database_setup.psycopg2.connect")
    def test_insert_languages(self, mock_connect, manager):
        """Test inserting languages"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        languages = {"English", "Spanish"}
        manager.insert_languages(mock_conn, languages)

        assert mock_cursor.execute.call_count == 2
        mock_conn.commit.assert_called()

    @patch("database_setup.psycopg2.connect")
    def test_get_genre_id(self, mock_connect, manager):
        """Test getting genre ID"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"genre_id": 1}
        mock_conn.cursor.return_value = mock_cursor

        genre_id = manager.get_genre_id(mock_conn, "Action")
        assert genre_id == 1

    @patch("database_setup.psycopg2.connect")
    def test_get_country_id(self, mock_connect, manager):
        """Test getting country ID"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"country_id": 1}
        mock_conn.cursor.return_value = mock_cursor

        country_id = manager.get_country_id(mock_conn, "United States")
        assert country_id == 1

    @patch("database_setup.psycopg2.connect")
    def test_get_language_id(self, mock_connect, manager):
        """Test getting language ID"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"language_id": 1}
        mock_conn.cursor.return_value = mock_cursor

        language_id = manager.get_language_id(mock_conn, "English")
        assert language_id == 1

    @patch.object(DatabaseManager, "insert_movies")
    @patch.object(DatabaseManager, "insert_languages")
    @patch.object(DatabaseManager, "insert_countries")
    @patch.object(DatabaseManager, "insert_genres")
    @patch.object(DatabaseManager, "load_csv_data")
    @patch.object(DatabaseManager, "get_db_connection")
    def test_seed_database(
        self,
        mock_db_conn,
        mock_load_csv,
        mock_insert_genres,
        mock_insert_countries,
        mock_insert_languages,
        mock_insert_movies,
        manager,
    ):
        """Test database seeding"""
        mock_conn = MagicMock()
        mock_db_conn.return_value = mock_conn
        mock_load_csv.return_value = [
            {
                "names": "The Matrix",
                "genre": "Action, Sci-Fi",
                "country": "United States",
                "orig_lang": "English",
            }
        ]

        manager.seed_database("imdb_movies.csv")

        mock_load_csv.assert_called_once()
        mock_insert_genres.assert_called_once()
        mock_insert_countries.assert_called_once()
        mock_insert_languages.assert_called_once()
        mock_insert_movies.assert_called_once()


class TestDatabaseManagerErrorHandling:
    """Tests for error handling in DatabaseManager"""

    @pytest.fixture
    def manager(self):
        """Create a DatabaseManager instance"""
        return DatabaseManager()

    @patch("database_setup.psycopg2.connect")
    def test_create_database_connection_error(self, mock_connect, manager):
        """Test handling connection error during database creation"""
        import psycopg2
        mock_connect.side_effect = psycopg2.Error("Connection failed")

        with pytest.raises(psycopg2.Error):
            manager.create_database()

    @patch("database_setup.psycopg2.connect")
    def test_create_tables_connection_error(self, mock_connect, manager):
        """Test handling connection error during table creation"""
        import psycopg2
        mock_connect.side_effect = psycopg2.Error("Connection failed")

        with pytest.raises(psycopg2.Error):
            manager.create_tables()
