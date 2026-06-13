"""GCP Secrets Manager utility for retrieving database credentials"""
from typing import Optional
from google.cloud import secretmanager


class SecretsManager:
    """Manages retrieval of secrets from GCP Secret Manager"""

    def __init__(self, project_id: Optional[str] = None) -> None:
        """Initializes the secrets manager with optional GCP project ID"""
        self.client = secretmanager.SecretManagerServiceClient()
        self.project_id = project_id

    def get_secret(self, secret_name: str) -> str:
        """Returns secret string value by name from GCP Secret Manager"""
        try:
            name = f"projects/{self.project_id}/secrets/{secret_name}/versions/latest"
            response = self.client.access_secret_version(
                request={"name": name})
            return response.payload.data.decode("UTF-8")
        except Exception as e:
            raise RuntimeError(
                f"Failed to retrieve secret '{secret_name}': {str(e)}")

    def get_database_config(self) -> dict[str, str | int]:
        """Returns database configuration dict from GCP secrets"""
        config = {
            "dbname": self.get_secret("db-name"),
            "user": self.get_secret("db-user"),
            "password": self.get_secret("db-password"),
            "host": self.get_secret("db-host"),
            "port": int(self.get_secret("db-port")),
        }
        return config

    def get_admin_password(self) -> str:
        """Returns admin password from GCP secrets"""
        return self.get_secret("db-admin-password")
