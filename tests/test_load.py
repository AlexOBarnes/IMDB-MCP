"""Tests for vector store operations"""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from load import VectorStore, create_vector_store
from transform import create_embedding_generator


class TestVectorStore:
    """Tests for VectorStore class"""

    @pytest.fixture
    def vector_store(self):
        """Create a VectorStore for testing"""
        embedding_gen = create_embedding_generator()
        return VectorStore(embedding_gen)

    def test_init(self, vector_store):
        """Test VectorStore initialization"""
        assert vector_store is not None
        assert vector_store.embedding_generator is not None

    @patch("load.psycopg2.connect")
    def test_get_connection(self, mock_connect, vector_store):
        """Test getting database connection"""
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        conn = vector_store.get_connection()
        assert conn is not None

    @patch("load.psycopg2.connect")
    def test_get_cursor(self, mock_connect, vector_store):
        """Test getting database cursor"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        cursor = vector_store.get_cursor(mock_conn)
        assert cursor is not None

    @patch("load.psycopg2.connect")
    def test_enable_pgvector_extension(self, mock_connect, vector_store):
        """Test enabling pgvector extension"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        vector_store.enable_pgvector_extension()
        mock_cursor.execute.assert_called()

    @patch("load.psycopg2.connect")
    def test_add_embedding_column(self, mock_connect, vector_store):
        """Test adding embedding column to movies table"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        vector_store.add_embedding_column()
        mock_cursor.execute.assert_called()

    @patch("load.psycopg2.connect")
    def test_create_embedding_index(self, mock_connect, vector_store):
        """Test creating vector index"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        vector_store.create_embedding_index()
        mock_cursor.execute.assert_called()

    @patch("load.psycopg2.connect")
    def test_update_movie_embedding(self, mock_connect, vector_store):
        """Test updating a single movie embedding"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        embedding = np.random.randn(512)
        vector_store.update_movie_embedding(1, embedding)

        mock_cursor.execute.assert_called()

    @patch("load.psycopg2.connect")
    def test_batch_update_embeddings(self, mock_connect, vector_store):
        """Test batch updating embeddings"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        embeddings_data = [
            (1, np.random.randn(512)),
            (2, np.random.randn(512)),
            (3, np.random.randn(512)),
        ]

        vector_store.batch_update_embeddings(embeddings_data)
        assert mock_cursor.execute.call_count >= 3

    @patch("load.psycopg2.connect")
    def test_semantic_search(self, mock_connect, vector_store):
        """Test semantic search"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = [
            {
                "movie_id": 1,
                "title": "The Matrix",
                "release_date": "1999-03-31",
                "score": 8.7,
                "overview": "A hacker discovers reality is a simulation",
                "budget": 63000000,
                "revenue": 467222728,
                "language_name": "English",
                "country_name": "United States",
                "genre_names": ["Action", "Sci-Fi"],
                "similarity": 0.85,
            }
        ]
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        results = vector_store.semantic_search("action movie about reality")
        assert isinstance(results, list)
        if len(results) > 0:
            assert "similarity" in results[0]

    @patch("load.psycopg2.connect")
    def test_semantic_search_empty_query(self, mock_connect, vector_store):
        """Test semantic search with empty query"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = []
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        results = vector_store.semantic_search("")
        assert isinstance(results, list)

    @patch("load.psycopg2.connect")
    def test_get_similar_movies(self, mock_connect, vector_store):
        """Test getting similar movies"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()

        # Mock first query to get embedding
        mock_cursor.fetchone.return_value = {"embedding": [0.1] * 512}

        # Mock second query to get similar movies
        mock_cursor.fetchall.return_value = [
            {
                "movie_id": 2,
                "title": "Inception",
                "release_date": "2010-07-16",
                "score": 8.8,
                "overview": "A skilled thief who steals corporate secrets",
                "budget": 160000000,
                "revenue": 839671654,
                "language_name": "English",
                "country_name": "United States",
                "genre_names": ["Action", "Sci-Fi", "Thriller"],
                "similarity": 0.78,
            }
        ]

        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        results = vector_store.get_similar_movies(1)
        assert isinstance(results, list)

    @patch("load.psycopg2.connect")
    def test_get_similar_movies_not_found(self, mock_connect, vector_store):
        """Test getting similar movies when reference movie not found"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = None
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        results = vector_store.get_similar_movies(99999)
        assert isinstance(results, list)
        assert len(results) == 0

    @patch("load.psycopg2.connect")
    def test_hybrid_search(self, mock_connect, vector_store):
        """Test hybrid search"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = [
            {
                "movie_id": 1,
                "title": "The Matrix",
                "release_date": "1999-03-31",
                "score": 8.7,
                "overview": "A hacker discovers reality is a simulation",
                "budget": 63000000,
                "revenue": 467222728,
                "language_name": "English",
                "country_name": "United States",
                "genre_names": ["Action", "Sci-Fi"],
                "semantic_score": 0.85,
                "keyword_score": 1.0,
                "hybrid_score": 0.895,
            }
        ]
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        results = vector_store.hybrid_search(
            "action movie", semantic_weight=0.7)
        assert isinstance(results, list)

    @patch("load.psycopg2.connect")
    def test_get_movie_by_id(self, mock_connect, vector_store):
        """Test getting movie by ID"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {
            "movie_id": 1,
            "title": "The Matrix",
            "release_date": "1999-03-31",
            "score": 8.7,
            "overview": "A hacker discovers reality is a simulation",
            "budget": 63000000,
            "revenue": 467222728,
            "language_name": "English",
            "country_name": "United States",
            "genre_names": ["Action", "Sci-Fi"],
        }
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        movie = vector_store.get_movie_by_id(1)
        assert movie is not None
        assert movie["title"] == "The Matrix"

    @patch("load.psycopg2.connect")
    def test_get_movie_by_id_not_found(self, mock_connect, vector_store):
        """Test getting movie by ID when not found"""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = None
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        movie = vector_store.get_movie_by_id(99999)
        assert movie is None


class TestCreateVectorStore:
    """Tests for factory function"""

    def test_create_default_vector_store(self):
        """Test creating vector store with defaults"""
        vs = create_vector_store()
        assert isinstance(vs, VectorStore)
        assert vs.embedding_generator is not None

    def test_create_vector_store_with_generator(self):
        """Test creating vector store with custom generator"""
        gen = create_embedding_generator()
        vs = create_vector_store(gen)
        assert isinstance(vs, VectorStore)
        assert vs.embedding_generator is gen
