"""Tests for MCP server and tools in the movie API"""
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from mcp_server import (
    get_movies_tool,
    get_movie_info_tool,
    get_movies_by_genre_tool,
    search_movies_tool,
    get_movie_stats_tool,
    semantic_search_tool,
    get_similar_movies_tool,
    hybrid_search_tool,
    get_movie_by_id_tool,
)


class TestGetMoviesTool:
    """Tests for get_movies tool"""

    @patch("mcp_server.get_all_movies")
    def test_get_movies_tool_returns_list(self, mock_get_movies, sample_movies):
        """Test that get_movies_tool returns a formatted response"""
        mock_get_movies.return_value = sample_movies

        result = get_movies_tool(limit=10)
        assert isinstance(result, str)
        assert "Matrix" in result or "movies" in result.lower()

    @patch("mcp_server.get_all_movies")
    def test_get_movies_tool_with_limit(self, mock_get_movies, sample_movies):
        """Test that get_movies_tool respects limit parameter"""
        mock_get_movies.return_value = sample_movies[:1]

        result = get_movies_tool(limit=1)
        assert isinstance(result, str)

    @patch("mcp_server.get_all_movies")
    def test_get_movies_tool_empty_result(self, mock_get_movies):
        """Test that get_movies_tool handles empty results"""
        mock_get_movies.return_value = []

        result = get_movies_tool()
        assert isinstance(result, str)


class TestGetMovieInfoTool:
    """Tests for get_movie_info tool"""

    @patch("mcp_server.get_movie_by_id")
    def test_get_movie_info_tool_returns_movie(self, mock_get_movie, sample_movie):
        """Test that get_movie_info_tool returns movie information"""
        mock_get_movie.return_value = sample_movie

        result = get_movie_info_tool(movie_id=1)
        assert isinstance(result, str)
        assert "Matrix" in result

    @patch("mcp_server.get_movie_by_id")
    def test_get_movie_info_tool_not_found(self, mock_get_movie):
        """Test that get_movie_info_tool handles missing movie"""
        mock_get_movie.return_value = None

        result = get_movie_info_tool(movie_id=99999)
        assert isinstance(result, str)
        assert "not found" in result.lower() or "No movie" in result


class TestGetMoviesByGenreTool:
    """Tests for get_movies_by_genre tool"""

    @patch("mcp_server.get_movies_by_genre")
    def test_get_movies_by_genre_tool_returns_list(self, mock_get_movies, sample_movies):
        """Test that get_movies_by_genre_tool returns movies"""
        mock_get_movies.return_value = sample_movies

        result = get_movies_by_genre_tool(genre="Action")
        assert isinstance(result, str)

    @patch("mcp_server.get_movies_by_genre")
    def test_get_movies_by_genre_tool_empty(self, mock_get_movies):
        """Test that get_movies_by_genre_tool handles empty results"""
        mock_get_movies.return_value = []

        result = get_movies_by_genre_tool(genre="NonexistentGenre")
        assert isinstance(result, str)


class TestSearchMoviesTool:
    """Tests for search_movies tool"""

    @patch("mcp_server.get_movies_by_title")
    def test_search_movies_tool_returns_results(self, mock_search, sample_movies):
        """Test that search_movies_tool returns search results"""
        mock_search.return_value = sample_movies[:1]

        result = search_movies_tool(query="Matrix")
        assert isinstance(result, str)
        assert "Matrix" in result

    @patch("mcp_server.get_movies_by_title")
    def test_search_movies_tool_no_results(self, mock_search):
        """Test that search_movies_tool handles no results"""
        mock_search.return_value = []

        result = search_movies_tool(query="NonexistentMovie")
        assert isinstance(result, str)


class TestGetMovieStatsTool:
    """Tests for get_movie_stats tool"""

    @patch("mcp_server.get_movie_count")
    @patch("mcp_server.get_genres")
    @patch("mcp_server.get_countries")
    def test_get_movie_stats_tool_returns_stats(
        self, mock_countries, mock_genres, mock_count
    ):
        """Test that get_movie_stats_tool returns statistics"""
        mock_count.return_value = 100
        mock_genres.return_value = [{"genre_name": "Action"}]
        mock_countries.return_value = [{"country_name": "United States"}]

        result = get_movie_stats_tool()
        assert isinstance(result, str)
        assert "100" in result or "statistics" in result.lower()


class TestToolInputValidation:
    """Tests for tool input validation"""

    def test_get_movie_info_tool_invalid_id_type(self):
        """Test that get_movie_info_tool handles invalid ID type"""
        with pytest.raises((TypeError, ValueError)):
            get_movie_info_tool(movie_id="invalid")

    @patch("mcp_server.get_movies_by_genre")
    def test_get_movies_by_genre_tool_with_empty_genre(self, mock_get_movies):
        """Test that get_movies_by_genre_tool handles empty genre"""
        mock_get_movies.return_value = []
        result = get_movies_by_genre_tool(genre="")
        assert isinstance(result, str)


class TestSemanticSearchTool:
    """Tests for semantic_search_tool"""

    @patch("mcp_server.create_vector_store")
    def test_semantic_search_tool_returns_results(self, mock_vs, sample_movies):
        """Test that semantic_search_tool returns formatted results"""
        mock_store = MagicMock()
        mock_store.semantic_search.return_value = sample_movies
        mock_vs.return_value = mock_store

        result = semantic_search_tool(query="action movie", limit=10)
        assert isinstance(result, str)
        assert "similar" in result.lower() or "found" in result.lower()

    @patch("mcp_server.create_vector_store")
    def test_semantic_search_tool_empty_query(self, mock_vs):
        """Test that semantic_search_tool handles empty query"""
        result = semantic_search_tool(query="")
        assert isinstance(result, str)
        assert "error" in result.lower()

    @patch("mcp_server.create_vector_store")
    def test_semantic_search_tool_no_results(self, mock_vs):
        """Test that semantic_search_tool handles no results"""
        mock_store = MagicMock()
        mock_store.semantic_search.return_value = []
        mock_vs.return_value = mock_store

        result = semantic_search_tool(query="obscure movie")
        assert isinstance(result, str)
        assert "not found" in result.lower()


class TestGetSimilarMoviesTool:
    """Tests for get_similar_movies_tool"""

    @patch("mcp_server.get_movie_by_id")
    @patch("mcp_server.create_vector_store")
    def test_get_similar_movies_tool_returns_results(
        self, mock_vs, mock_get_movie, sample_movie, sample_movies
    ):
        """Test that get_similar_movies_tool returns similar movies"""
        mock_get_movie.return_value = sample_movie
        mock_store = MagicMock()
        mock_store.get_similar_movies.return_value = sample_movies[1:]
        mock_vs.return_value = mock_store

        result = get_similar_movies_tool(movie_id=1)
        assert isinstance(result, str)
        assert "similar" in result.lower()

    @patch("mcp_server.get_movie_by_id")
    def test_get_similar_movies_tool_invalid_id(self, mock_get_movie):
        """Test that get_similar_movies_tool handles invalid ID"""
        result = get_similar_movies_tool(movie_id=-1)
        assert isinstance(result, str)
        assert "error" in result.lower()

    @patch("mcp_server.get_movie_by_id")
    def test_get_similar_movies_tool_movie_not_found(self, mock_get_movie):
        """Test that get_similar_movies_tool handles missing movie"""
        mock_get_movie.return_value = None

        result = get_similar_movies_tool(movie_id=99999)
        assert isinstance(result, str)
        assert "not found" in result.lower()


class TestHybridSearchTool:
    """Tests for hybrid_search_tool"""

    @patch("mcp_server.create_vector_store")
    def test_hybrid_search_tool_returns_results(self, mock_vs, sample_movies):
        """Test that hybrid_search_tool returns results"""
        mock_store = MagicMock()
        mock_store.hybrid_search.return_value = sample_movies
        mock_vs.return_value = mock_store

        result = hybrid_search_tool(
            query="action thriller", semantic_weight=0.7)
        assert isinstance(result, str)
        assert "hybrid" in result.lower() or "search" in result.lower()

    @patch("mcp_server.create_vector_store")
    def test_hybrid_search_tool_empty_query(self, mock_vs):
        """Test that hybrid_search_tool handles empty query"""
        result = hybrid_search_tool(query="", semantic_weight=0.7)
        assert isinstance(result, str)
        assert "error" in result.lower()

    @patch("mcp_server.create_vector_store")
    def test_hybrid_search_tool_invalid_weight(self, mock_vs):
        """Test that hybrid_search_tool handles invalid weight"""
        mock_store = MagicMock()
        mock_store.hybrid_search.return_value = []
        mock_vs.return_value = mock_store

        # Should normalize invalid weight
        result = hybrid_search_tool(query="movie", semantic_weight=1.5)
        assert isinstance(result, str)

    @patch("mcp_server.create_vector_store")
    def test_hybrid_search_tool_no_results(self, mock_vs):
        """Test that hybrid_search_tool handles no results"""
        mock_store = MagicMock()
        mock_store.hybrid_search.return_value = []
        mock_vs.return_value = mock_store

        result = hybrid_search_tool(query="obscure query")
        assert isinstance(result, str)
        assert "not found" in result.lower()


class TestGetMovieByIdTool:
    """Tests for get_movie_by_id_tool"""

    @patch("mcp_server.create_vector_store")
    def test_get_movie_by_id_tool_returns_movie(self, mock_vs, sample_movie):
        """Test that get_movie_by_id_tool returns movie"""
        mock_store = MagicMock()
        mock_store.get_movie_by_id.return_value = sample_movie
        mock_vs.return_value = mock_store

        result = get_movie_by_id_tool(movie_id=1)
        assert isinstance(result, str)
        assert "title" in result.lower() or "matrix" in result.lower()

    @patch("mcp_server.create_vector_store")
    def test_get_movie_by_id_tool_not_found(self, mock_vs):
        """Test that get_movie_by_id_tool handles missing movie"""
        mock_store = MagicMock()
        mock_store.get_movie_by_id.return_value = None
        mock_vs.return_value = mock_store

        result = get_movie_by_id_tool(movie_id=99999)
        assert isinstance(result, str)
        assert "not found" in result.lower()

    @patch("mcp_server.create_vector_store")
    def test_get_movie_by_id_tool_invalid_id(self, mock_vs):
        """Test that get_movie_by_id_tool handles invalid ID"""
        result = get_movie_by_id_tool(movie_id="invalid")
        assert isinstance(result, str)
        assert "error" in result.lower()
