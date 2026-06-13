"""Tests for embedding transformation module"""
import pytest
import pandas as pd
import numpy as np
from transform import EmbeddingGenerator, create_embedding_generator


class TestEmbeddingGenerator:
    """Tests for EmbeddingGenerator class"""

    @pytest.fixture
    def generator(self):
        """Create an EmbeddingGenerator for testing"""
        return EmbeddingGenerator()

    def test_init(self, generator):
        """Test EmbeddingGenerator initialization"""
        assert generator is not None
        assert generator.embedding_dim > 0

    def test_generate_embedding(self, generator):
        """Test generating a single embedding"""
        text = "This is a test movie description"
        embedding = generator.generate_embedding(text)

        assert isinstance(embedding, np.ndarray)
        assert embedding.shape[0] == generator.embedding_dim

    def test_generate_embedding_empty_text(self, generator):
        """Test generating embedding for empty text"""
        embedding = generator.generate_embedding("")
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape[0] == generator.embedding_dim
        assert np.allclose(embedding, 0)

    def test_transform_dataframe(self, generator):
        """Test transforming a dataframe with embeddings"""
        df = pd.DataFrame({
            "movie_id": [1, 2, 3],
            "title": ["Movie A", "Movie B", "Movie C"],
            "overview": [
                "This is a test movie description",
                "Another movie description",
                "A third movie description"
            ]
        })

        result = generator.transform(df)

        assert "embedding" in result.columns
        assert len(result) == len(df)
        assert all(isinstance(emb, np.ndarray) for emb in result["embedding"])
        assert all(
            emb.shape[0] == generator.embedding_dim for emb in result["embedding"])

    def test_transform_with_missing_values(self, generator):
        """Test transforming a dataframe with missing overview values"""
        df = pd.DataFrame({
            "movie_id": [1, 2, 3],
            "title": ["Movie A", "Movie B", "Movie C"],
            "overview": ["Valid description", None, ""]
        })

        result = generator.transform(df)

        assert "embedding" in result.columns
        assert len(result) == len(df)
        assert all(isinstance(emb, np.ndarray) for emb in result["embedding"])

    def test_transform_custom_column(self, generator):
        """Test transforming a dataframe with custom text column"""
        df = pd.DataFrame({
            "movie_id": [1, 2],
            "title": ["Movie A", "Movie B"],
            "description": ["First description", "Second description"]
        })

        result = generator.transform(df, text_column="description")

        assert "embedding" in result.columns
        assert len(result) == 2

    def test_embedding_dimension(self, generator):
        """Test getting embedding dimension"""
        dim = generator.get_embedding_dimension()
        assert dim == generator.embedding_dim
        assert dim > 0


class TestCreateEmbeddingGenerator:
    """Tests for factory function"""

    def test_create_default_generator(self):
        """Test creating generator with default model"""
        generator = create_embedding_generator()
        assert isinstance(generator, EmbeddingGenerator)
        assert generator.embedding_dim > 0

    def test_create_custom_model(self):
        """Test creating generator with custom model"""
        # This test uses the default to avoid downloading multiple models
        generator = create_embedding_generator("google/embedding-gemma-300m")
        assert isinstance(generator, EmbeddingGenerator)
        assert generator.embedding_dim > 0

    def test_create_generator_with_model_name(self):
        """Test creating generator with specific model"""
        generator = create_embedding_generator(
            model_name="sentence-transformers/distiluse-base-multilingual-cased-v2"
        )
        assert isinstance(generator, EmbeddingGenerator)
