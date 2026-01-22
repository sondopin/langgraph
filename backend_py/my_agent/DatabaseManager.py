import requests
import os
from typing import List, Any


class DatabaseManager:
    def __init__(self):
        self.endpoint_url = os.getenv("DB_ENDPOINT_URL")
        # Add Trino-specific configuration if needed
        self.query_engine = "Trino"  # Track that we're using Trino
        self.data_format = "Iceberg"  # Track that data is in Iceberg format

    def get_schema(self, uuid: str) -> str:
        """Retrieve the database schema from Trino/Iceberg tables.
        
        Returns schema information for star schema structure including:
        - Fact tables (traffic measurements)
        - Dimension tables (sensors, locations, time, etc.)
        """
        try:
            response = requests.get(
                f"{self.endpoint_url}/get-schema/{uuid}"
            )
            response.raise_for_status()
            schema = response.json()['schema']
            # Add context about the query engine and format
            return f"Query Engine: {self.query_engine}\\nData Format: {self.data_format}\\n\\n{schema}"
        except requests.RequestException as e:
            raise Exception(f"Error fetching schema from Trino: {str(e)}")

    def execute_query(self, uuid: str, query: str) -> List[Any]:
        """Execute Trino SQL query on Iceberg tables and return results.
        
        Args:
            uuid: Project/database identifier
            query: Trino SQL query string
            
        Returns:
            Query results as list of rows
            
        Note:
            - Query should use Trino SQL syntax
            - Identifiers should use double quotes
            - Results are from Iceberg tables stored in MinIO
        """
        try:
            response = requests.post(
                f"{self.endpoint_url}/execute-query",
                json={"uuid": uuid, "query": query}
            )
            response.raise_for_status()
            return response.json()['results']
        except requests.RequestException as e:
            raise Exception(f"Error executing Trino query on Iceberg tables: {str(e)}")