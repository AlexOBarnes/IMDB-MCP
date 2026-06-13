"""Database initialization and seeding script for the MCP Movie API"""
import csv
import os
from typing import List
import psycopg2
from psycopg2 import extras
from transform import create_embedding_generator
from load import create_vector_store
from utils import SecretsManager


class DatabaseManager:
    """Manages database setup and seeding operations"""

    def __init__(self, admin_user: str = "postgres", admin_password: str = "") -> None:
        """Initializes database manager with GCP Secret Manager credentials"""
        self.admin_user = admin_user
        self.admin_password = admin_password
        self._secrets_manager = self._get_secrets_manager()
        db_config = self._secrets_manager.get_database_config()
        self.host = db_config["host"]
        self.port = db_config["port"]
        self.db_name = db_config["dbname"]
        self.db_user = db_config["user"]

        if not self.admin_password:
            self.admin_password = self._secrets_manager.get_admin_password()

    def _get_secrets_manager(self) -> SecretsManager:
        """Returns secrets manager initialized with GCP project ID"""
        project_id = os.getenv("GCP_PROJECT_ID")
        if not project_id:
            raise ValueError("GCP_PROJECT_ID environment variable is required")
        return SecretsManager(project_id=project_id)

    def get_admin_connection(self):
        """Get connection with admin privileges"""
        return psycopg2.connect(
            dbname="postgres",
            user=self.admin_user,
            password=self.admin_password,
            host=self.host,
            port=self.port
        )

    def get_db_connection(self):
        """Get connection to the movie database"""
        return psycopg2.connect(
            dbname=self.db_name,
            user=self.db_user,
            host=self.host,
            port=self.port
        )

    def create_database(self):
        """Create the database if it doesn't exist"""
        try:
            conn = self.get_admin_connection()
            conn.autocommit = True
            cursor = conn.cursor()

            # Check if database exists
            cursor.execute(
                f"SELECT 1 FROM pg_database WHERE datname = '{self.db_name}'"
            )
            if cursor.fetchone():
                print(f"Database '{self.db_name}' already exists")
                cursor.close()
                conn.close()
                return

            # Create database
            cursor.execute(f"CREATE DATABASE {self.db_name}")
            print(f"Database '{self.db_name}' created successfully")

            cursor.close()
            conn.close()
        except psycopg2.Error as e:
            print(f"Error creating database: {e}")
            raise

    def create_tables(self):
        """Create all necessary tables"""
        try:
            conn = self.get_db_connection()
            cursor = conn.cursor()

            try:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
                print("pgvector extension enabled")
            except psycopg2.Error as e:
                print(f"Warning: Could not enable pgvector: {e}")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS genre (
                    genre_id SERIAL PRIMARY KEY,
                    genre_name VARCHAR(100) UNIQUE NOT NULL
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS country (
                    country_id SERIAL PRIMARY KEY,
                    country_name VARCHAR(100) UNIQUE NOT NULL
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS languages (
                    language_id SERIAL PRIMARY KEY,
                    language_name VARCHAR(100) UNIQUE NOT NULL
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS movies (
                    movie_id SERIAL PRIMARY KEY,
                    title VARCHAR(255) UNIQUE NOT NULL,
                    release_date DATE,
                    score DECIMAL(3, 1),
                    overview TEXT,
                    budget BIGINT DEFAULT 0,
                    revenue BIGINT DEFAULT 0,
                    language_id INTEGER REFERENCES languages(language_id),
                    country_id INTEGER REFERENCES country(country_id),
                    embedding vector(512)
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS movie_genres (
                    movie_id INTEGER REFERENCES movies(movie_id) ON DELETE CASCADE,
                    genre_id INTEGER REFERENCES genre(genre_id) ON DELETE CASCADE,
                    PRIMARY KEY (movie_id, genre_id)
                )
            """)

            conn.commit()
            cursor.close()
            conn.close()
        except psycopg2.Error as e:
            print(f"Error creating tables: {e}")
            raise

    def load_csv_data(self, csv_file: str):
        """Load data from CSV file"""
        try:
            with open(csv_file, "r", encoding="UTF-8") as f:
                reader = csv.DictReader(f)
                movies = list(reader)

            print(f"Loaded {len(movies)} movies from CSV")
            return movies
        except FileNotFoundError:
            print(f"CSV file not found: {csv_file}")
            raise

    def insert_genres(self, conn, genres: set):
        """Insert genres into the database"""
        cursor = conn.cursor()
        for genre_name in genres:
            try:
                cursor.execute(
                    "INSERT INTO genre (genre_name) VALUES (%s) ON CONFLICT DO NOTHING",
                    (genre_name,)
                )
            except psycopg2.Error as e:
                print(f"Error inserting genre {genre_name}: {e}")
        conn.commit()
        cursor.close()

    def insert_countries(self, conn, countries: set):
        """Insert countries into the database"""
        cursor = conn.cursor()
        for country_name in countries:
            try:
                cursor.execute(
                    "INSERT INTO country (country_name) VALUES (%s) ON CONFLICT DO NOTHING",
                    (country_name,)
                )
            except psycopg2.Error as e:
                print(f"Error inserting country {country_name}: {e}")
        conn.commit()
        cursor.close()

    def insert_languages(self, conn, languages: set):
        """Insert languages into the database"""
        cursor = conn.cursor()
        for lang_name in languages:
            try:
                cursor.execute(
                    "INSERT INTO languages (language_name) VALUES (%s) ON CONFLICT DO NOTHING",
                    (lang_name,)
                )
            except psycopg2.Error as e:
                print(f"Error inserting language {lang_name}: {e}")
        conn.commit()
        cursor.close()

    def get_genre_id(self, conn, genre_name: str):
        """Get genre ID from genre name"""
        cursor = conn.cursor(cursor_factory=extras.RealDictCursor)
        cursor.execute(
            "SELECT genre_id FROM genre WHERE genre_name = %s",
            (genre_name,)
        )
        result = cursor.fetchone()
        cursor.close()
        return result["genre_id"] if result else None

    def get_country_id(self, conn, country_name: str):
        """Get country ID from country name"""
        cursor = conn.cursor(cursor_factory=extras.RealDictCursor)
        cursor.execute(
            "SELECT country_id FROM country WHERE country_name = %s",
            (country_name,)
        )
        result = cursor.fetchone()
        cursor.close()
        return result["country_id"] if result else None

    def get_language_id(self, conn, language_name: str):
        """Get language ID from language name"""
        cursor = conn.cursor(cursor_factory=extras.RealDictCursor)
        cursor.execute(
            "SELECT language_id FROM languages WHERE language_name = %s",
            (language_name,)
        )
        result = cursor.fetchone()
        cursor.close()
        return result["language_id"] if result else None

    def insert_movies(self, conn, movies: List[dict]):
        """Insert movies and their genres into the database"""
        cursor = conn.cursor(cursor_factory=extras.RealDictCursor)

        for idx, movie in enumerate(movies):
            try:
                # Get IDs
                country_id = self.get_country_id(
                    conn, movie.get("country", "Unknown"))
                language_id = self.get_language_id(
                    conn, movie.get("orig_lang", "Unknown"))

                if not country_id or not language_id:
                    print(
                        f"Skipping movie {movie.get('names', 'Unknown')}: missing country or language")
                    continue

                # Insert movie
                cursor.execute("""
                    INSERT INTO movies 
                    (title, release_date, score, overview, budget, revenue, country_id, language_id)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (title) DO NOTHING
                    RETURNING movie_id
                """, (
                    movie.get("names", "Unknown"),
                    movie.get("date_x", None),
                    float(movie.get("score", 0)) if movie.get(
                        "score") else None,
                    movie.get("overview", ""),
                    int(movie.get("budget_x", 0)) if movie.get(
                        "budget_x") else 0,
                    int(movie.get("revenue", 0)) if movie.get("revenue") else 0,
                    country_id,
                    language_id
                ))

                result = cursor.fetchone()
                if result:
                    movie_id = result["movie_id"]

                    # Insert genres
                    genres = [g.strip() for g in movie.get(
                        "genre", "").split(",") if g.strip()]
                    for genre_name in genres:
                        genre_id = self.get_genre_id(conn, genre_name)
                        if genre_id:
                            cursor.execute("""
                                INSERT INTO movie_genres (movie_id, genre_id)
                                VALUES (%s, %s)
                                ON CONFLICT DO NOTHING
                            """, (movie_id, genre_id))

                if (idx + 1) % 100 == 0:
                    print(f"Inserted {idx + 1} movies...")

            except psycopg2.Error as e:
                print(
                    f"Error inserting movie {movie.get('names', 'Unknown')}: {e}")

        conn.commit()
        cursor.close()
        print(f"Completed inserting {len(movies)} movies")

    def seed_database(self, csv_file: str):
        """Main seeding function"""
        try:
            movies = self.load_csv_data(csv_file)
            conn = self.get_db_connection()

            genres = set()
            countries = set()
            languages = set()

            for movie in movies:
                genres.update([g.strip() for g in movie.get(
                    "genre", "").split(",") if g.strip()])
                countries.add(movie.get("country", "Unknown"))
                languages.add(movie.get("orig_lang", "Unknown"))

            print(
                f"Found {len(genres)} genres, {len(countries)} countries, {len(languages)} languages")

            self.insert_genres(conn, genres)
            self.insert_countries(conn, countries)
            self.insert_languages(conn, languages)

            self.insert_movies(conn, movies)

            conn.close()
            print("Database seeding completed successfully!")

            print("Generating embeddings for movies...")
            self.generate_embeddings()

            print("Creating vector index...")
            self.create_vector_index()

        except Exception as e:
            print(f"Error seeding database: {e}")
            raise

    def generate_embeddings(self):
        """Generate embeddings for all movies in the database"""
        try:
            embedding_gen = create_embedding_generator()
            vector_store = create_vector_store(embedding_gen)

            conn = self.get_db_connection()
            cursor = conn.cursor(cursor_factory=extras.RealDictCursor)

            cursor.execute(
                "SELECT movie_id, overview FROM movies WHERE embedding IS NULL ORDER BY movie_id")
            movies_to_embed = cursor.fetchall()

            if not movies_to_embed:
                print("All movies already have embeddings")
                cursor.close()
                conn.close()
                return

            print(
                f"Generating embeddings for {len(movies_to_embed)} movies...")

            batch_size = 32
            embeddings_data = []

            for idx, movie in enumerate(movies_to_embed):
                overview = movie.get("overview", "")
                if not overview:
                    overview = "No description available"

                embedding = embedding_gen.generate_embedding(overview)
                embeddings_data.append((movie["movie_id"], embedding))

                if (idx + 1) % batch_size == 0:
                    print(
                        f"Generated embeddings for {idx + 1}/{len(movies_to_embed)} movies...")

            vector_store.batch_update_embeddings(embeddings_data)

            cursor.close()
            conn.close()
            print(f"Embedding generation completed!")

        except Exception as e:
            print(f"Error generating embeddings: {e}")
            raise

    def create_vector_index(self):
        """Create vector indexes for similarity search and join optimization"""
        try:
            conn = self.get_db_connection()
            cursor = conn.cursor()

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS movies_embedding_idx 
                ON movies USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100)
            """)
            print("Vector index created successfully")

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS movies_embedding_not_null_idx 
                ON movies (movie_id) WHERE embedding IS NOT NULL
            """)
            print("Partial index for non-NULL embeddings created")

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS movies_language_id_idx 
                ON movies (language_id)
            """)
            print("Language ID index created")

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS movies_country_id_idx 
                ON movies (country_id)
            """)
            print("Country ID index created")

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS movies_title_idx 
                ON movies (title)
            """)
            print("Title index created")

            try:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
                print("pg_trgm extension enabled")
            except psycopg2.Error:
                print("Warning: pg_trgm extension not available (optional)")

            try:
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS movies_title_trgm_idx 
                    ON movies USING gist (title gist_trgm_ops)
                """)
                print("Title trigram index created for faster ILIKE searches")
            except psycopg2.Error:
                print("Note: Trigram index not available (pg_trgm may not be installed)")

            conn.commit()
            print("All indexes created successfully")
            cursor.close()
            conn.close()
        except psycopg2.Error as e:
            if "already exists" in str(e):
                print("Vector index already exists")
            else:
                print(f"Error creating vector index: {e}")
            conn.rollback()
            cursor.close()
            conn.close()


def main() -> None:
    """Main entry point for database setup"""
    import sys
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "imdb_movies.csv"
    manager = DatabaseManager()

    print("Creating database...")
    manager.create_database()

    print("Creating tables...")
    manager.create_tables()

    print(f"Seeding database from {csv_file}...")
    manager.seed_database(csv_file)


if __name__ == "__main__":
    main()
