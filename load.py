"""Load module for managing vector embeddings in the database"""
import os
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import psycopg2
from psycopg2 import extras, sql
from psycopg2.extensions import connection, cursor
from transform import create_embedding_generator, EmbeddingGenerator
from utils import SecretsManager


class VectorStore:
    """Manages vector embeddings in PostgreSQL with pgvector extension"""

    def __init__(self, embedding_generator: Optional[EmbeddingGenerator] = None) -> None:
        """Initializes the vector store with optional embedding generator"""
        self.embedding_generator = embedding_generator or create_embedding_generator()
        self._secrets_manager = None

    def _get_secrets_manager(self) -> SecretsManager:
        """Returns or initializes the secrets manager"""
        if self._secrets_manager is None:
            project_id = os.getenv("GCP_PROJECT_ID")
            self._secrets_manager = SecretsManager(project_id=project_id)
        return self._secrets_manager

    def get_connection(self) -> connection:
        """Returns a PostgreSQL database connection"""
        secrets = self._get_secrets_manager()
        db_config = secrets.get_database_config()
        return psycopg2.connect(**db_config)

    def get_cursor(self, conn: connection) -> cursor:
        """Returns a cursor with RealDictCursor factory"""
        return conn.cursor(cursor_factory=extras.RealDictCursor)

    def enable_pgvector_extension(self) -> None:
        """Enables pgvector extension in the database"""
        with self.get_connection() as conn:
            with self.get_cursor(conn) as cur:
                try:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    conn.commit()
                    print("pgvector extension enabled")
                except psycopg2.Error as e:
                    print(f"Could not enable pgvector: {e}")
                    conn.rollback()

    def add_embedding_column(self) -> None:
        """Adds embedding column to movies table if it doesn't exist"""
        embedding_dim = self.embedding_generator.get_embedding_dimension()

        with self.get_connection() as conn:
            with self.get_cursor(conn) as cur:
                try:
                    cur.execute(f"""
                        ALTER TABLE movies 
                        ADD COLUMN embedding vector({embedding_dim})
                    """)
                    conn.commit()
                    print(
                        f"Added embedding column with dimension {embedding_dim}")
                except psycopg2.Error as e:
                    if "already exists" in str(e):
                        print("Embedding column already exists")
                    else:
                        print(f"Error adding embedding column: {e}")
                    conn.rollback()

    def create_embedding_index(self) -> None:
        """Creates multiple indexes for optimized vector search performance"""
        with self.get_connection() as conn:
            with self.get_cursor(conn) as cur:
                try:
                    cur.execute("""
                        CREATE INDEX IF NOT EXISTS movies_embedding_idx 
                        ON movies USING ivfflat (embedding vector_cosine_ops)
                        WITH (lists = 100)
                    """)
                    print("Created IVFFlat vector index")

                    cur.execute("""
                        CREATE INDEX IF NOT EXISTS movies_embedding_not_null_idx 
                        ON movies (movie_id) WHERE embedding IS NOT NULL
                    """)
                    print("Created partial index for non-NULL embeddings")

                    cur.execute("""
                        CREATE INDEX IF NOT EXISTS movies_language_id_idx 
                        ON movies (language_id)
                    """)
                    print("Created language_id index")

                    cur.execute("""
                        CREATE INDEX IF NOT EXISTS movies_country_id_idx 
                        ON movies (country_id)
                    """)
                    print("Created country_id index")

                    # Index on title for text search
                    cur.execute("""
                        CREATE INDEX IF NOT EXISTS movies_title_idx 
                        ON movies (title)
                    """)
                    print("Created title index")

                    # Trigram index for ILIKE pattern matching (hybrid search)
                    try:
                        cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
                        print("Enabled pg_trgm extension")

                        cur.execute("""
                            CREATE INDEX IF NOT EXISTS movies_title_trgm_idx 
                            ON movies USING gist (title gist_trgm_ops)
                        """)
                        print("Created title trigram GiST index for ILIKE searches")
                    except psycopg2.Error:
                        print(
                            "Note: pg_trgm extension not available (optional enhancement)")

                    conn.commit()
                    print("All indexes created successfully")
                except psycopg2.Error as e:
                    if "already exists" in str(e):
                        print("Indexes already exist")
                    else:
                        print(f"Error creating indexes: {e}")
                    conn.rollback()

    def update_movie_embedding(self, movie_id: int, embedding: np.ndarray):
        """Update a movie's embedding"""
        embedding_list = embedding.tolist()

        with self.get_connection() as conn:
            with self.get_cursor(conn) as cur:
                cur.execute(
                    "UPDATE movies SET embedding = %s WHERE movie_id = %s",
                    (embedding_list, movie_id)
                )
                conn.commit()

    def batch_update_embeddings(self, embeddings_data: List[Tuple[int, np.ndarray]]):
        """
        Update multiple movie embeddings.

        Args:
            embeddings_data: List of (movie_id, embedding) tuples
        """
        with self.get_connection() as conn:
            with self.get_cursor(conn) as cur:
                for movie_id, embedding in embeddings_data:
                    embedding_list = embedding.tolist()
                    cur.execute(
                        "UPDATE movies SET embedding = %s WHERE movie_id = %s",
                        (embedding_list, movie_id)
                    )
                conn.commit()
            print(f"Updated {len(embeddings_data)} movie embeddings")

    def semantic_search(
        self, query: str, limit: int = 10, threshold: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        Search for movies using semantic similarity.

        Args:
            query: Search query text
            limit: Maximum number of results
            threshold: Minimum similarity score (0-1)

        Returns:
            List of movies with similarity scores
        """
        query_embedding = self.embedding_generator.generate_embedding(query)

        with self.get_connection() as conn:
            with self.get_cursor(conn) as cur:
                cur.execute("""
                    SELECT 
                        m.movie_id, m.title, m.release_date, m.score,
                        m.overview, m.budget, m.revenue,
                        l.language_name, c.country_name,
                        array_agg(g.genre_name) as genre_names,
                        (1 - (m.embedding <=> %s::vector)) as similarity
                    FROM movies m
                    LEFT JOIN languages l ON m.language_id = l.language_id
                    LEFT JOIN country c ON m.country_id = c.country_id
                    LEFT JOIN movie_genres mg ON m.movie_id = mg.movie_id
                    LEFT JOIN genre g ON mg.genre_id = g.genre_id
                    WHERE m.embedding IS NOT NULL
                        AND (1 - (m.embedding <=> %s::vector)) > %s
                    GROUP BY m.movie_id, l.language_name, c.country_name
                    ORDER BY similarity DESC
                    LIMIT %s
                """, (query_embedding.tolist(), query_embedding.tolist(), threshold, limit))

                results = list(cur.fetchall())

        return results

    def get_similar_movies(
        self, movie_id: int, limit: int = 10, threshold: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        Get similar movies to a given movie.

        Args:
            movie_id: ID of the reference movie
            limit: Maximum number of similar movies to return
            threshold: Minimum similarity score

        Returns:
            List of similar movies with similarity scores
        """
        with self.get_connection() as conn:
            with self.get_cursor(conn) as cur:
                # Get the target movie's embedding
                cur.execute(
                    "SELECT embedding FROM movies WHERE movie_id = %s", (movie_id,))
                result = cur.fetchone()

                if not result or not result.get("embedding"):
                    return []

                # Search for similar movies
                cur.execute("""
                    SELECT 
                        m.movie_id, m.title, m.release_date, m.score,
                        m.overview, m.budget, m.revenue,
                        l.language_name, c.country_name,
                        array_agg(g.genre_name) as genre_names,
                        (1 - (m.embedding <=> (SELECT embedding FROM movies WHERE movie_id = %s))) as similarity
                    FROM movies m
                    LEFT JOIN languages l ON m.language_id = l.language_id
                    LEFT JOIN country c ON m.country_id = c.country_id
                    LEFT JOIN movie_genres mg ON m.movie_id = mg.movie_id
                    LEFT JOIN genre g ON mg.genre_id = g.genre_id
                    WHERE m.movie_id != %s
                        AND m.embedding IS NOT NULL
                        AND (1 - (m.embedding <=> (SELECT embedding FROM movies WHERE movie_id = %s))) > %s
                    GROUP BY m.movie_id, l.language_name, c.country_name
                    ORDER BY similarity DESC
                    LIMIT %s
                """, (movie_id, movie_id, movie_id, threshold, limit))

                results = list(cur.fetchall())

        return results

    def hybrid_search(
        self,
        query: str,
        semantic_weight: float = 0.7,
        limit: int = 10,
        semantic_threshold: float = 0.2,
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining semantic and keyword matching.

        Args:
            query: Search query
            semantic_weight: Weight for semantic similarity (0-1)
            limit: Maximum number of results
            semantic_threshold: Minimum semantic similarity threshold

        Returns:
            List of movies with hybrid scores
        """
        query_embedding = self.embedding_generator.generate_embedding(query)
        keyword_weight = 1 - semantic_weight

        with self.get_connection() as conn:
            with self.get_cursor(conn) as cur:
                cur.execute("""
                    SELECT 
                        m.movie_id, m.title, m.release_date, m.score,
                        m.overview, m.budget, m.revenue,
                        l.language_name, c.country_name,
                        array_agg(g.genre_name) as genre_names,
                        (1 - (m.embedding <=> %s::vector)) as semantic_score,
                        CASE 
                            WHEN m.title ILIKE %s THEN 1.0
                            WHEN m.overview ILIKE %s THEN 0.5
                            ELSE 0.0
                        END as keyword_score,
                        (
                            %s * (1 - (m.embedding <=> %s::vector)) +
                            %s * CASE 
                                WHEN m.title ILIKE %s THEN 1.0
                                WHEN m.overview ILIKE %s THEN 0.5
                                ELSE 0.0
                            END
                        ) as hybrid_score
                    FROM movies m
                    LEFT JOIN languages l ON m.language_id = l.language_id
                    LEFT JOIN country c ON m.country_id = c.country_id
                    LEFT JOIN movie_genres mg ON m.movie_id = mg.movie_id
                    LEFT JOIN genre g ON mg.genre_id = g.genre_id
                    WHERE m.embedding IS NOT NULL
                        AND (1 - (m.embedding <=> %s::vector)) > %s
                    GROUP BY m.movie_id, l.language_name, c.country_name
                    ORDER BY hybrid_score DESC, semantic_score DESC
                    LIMIT %s
                """, (
                    query_embedding.tolist(),
                    f"%{query}%",
                    f"%{query}%",
                    semantic_weight,
                    query_embedding.tolist(),
                    keyword_weight,
                    f"%{query}%",
                    f"%{query}%",
                    query_embedding.tolist(),
                    semantic_threshold,
                    limit
                ))

                results = list(cur.fetchall())

        return results

    def get_movie_by_id(self, movie_id: int) -> Optional[Dict[str, Any]]:
        """Get a movie by ID"""
        with self.get_connection() as conn:
            with self.get_cursor(conn) as cur:
                cur.execute("""
                    SELECT 
                        m.movie_id, m.title, m.release_date, m.score,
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
                """, (movie_id,))

                movie = cur.fetchone()

        return movie


def create_vector_store(embedding_generator: Optional[EmbeddingGenerator] = None) -> VectorStore:
    """Factory function to create a vector store"""
    return VectorStore(embedding_generator)
