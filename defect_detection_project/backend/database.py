"""MySQL database utilities for defect log persistence."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List

import mysql.connector
from mysql.connector import Error


class DatabaseError(RuntimeError):
    """Raised when a database operation fails."""


class MySQLDatabase:
    """Simple MySQL wrapper for CRUD operations used by the API."""

    def __init__(self) -> None:
        self.config = {
            "host": os.getenv("MYSQL_HOST", "localhost"),
            "port": int(os.getenv("MYSQL_PORT", "3306")),
            "user": os.getenv("MYSQL_USER", "root"),
            "password": os.getenv("MYSQL_PASSWORD", "root"),
            "database": os.getenv("MYSQL_DB", "defect_detection"),
        }

    @contextmanager
    def connection(self):
        conn = None
        try:
            conn = mysql.connector.connect(**self.config)
            yield conn
        except Error as exc:
            raise DatabaseError(f"Database connection failed: {exc}") from exc
        finally:
            if conn and conn.is_connected():
                conn.close()

    def initialize(self) -> None:
        """Ensure required table exists."""
        query = """
        CREATE TABLE IF NOT EXISTS defect_logs (
            id INT AUTO_INCREMENT PRIMARY KEY,
            timestamp DATETIME NOT NULL,
            defect_type VARCHAR(100) NOT NULL,
            confidence FLOAT NOT NULL,
            image_path VARCHAR(255) NOT NULL,
            batch_id VARCHAR(100) NULL
        )
        """
        with self.connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query)
            conn.commit()
            cursor.close()

    def insert_logs(self, logs: Iterable[Dict[str, Any]]) -> None:
        """Insert one row per detected defect."""
        query = """
        INSERT INTO defect_logs (timestamp, defect_type, confidence, image_path, batch_id)
        VALUES (%s, %s, %s, %s, %s)
        """
        rows = [
            (
                log["timestamp"],
                log["defect_type"],
                float(log["confidence"]),
                log["image_path"],
                log.get("batch_id"),
            )
            for log in logs
        ]
        if not rows:
            return

        with self.connection() as conn:
            cursor = conn.cursor()
            cursor.executemany(query, rows)
            conn.commit()
            cursor.close()

    def fetch_logs(self, limit: int = 200) -> List[Dict[str, Any]]:
        """Get latest defect logs."""
        query = """
        SELECT id, timestamp, defect_type, confidence, image_path, batch_id
        FROM defect_logs
        ORDER BY timestamp DESC
        LIMIT %s
        """
        with self.connection() as conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute(query, (limit,))
            rows = cursor.fetchall()
            cursor.close()
        return rows

    def defect_stats(self) -> Dict[str, int]:
        """Aggregate defect frequency."""
        query = """
        SELECT defect_type, COUNT(*) AS count
        FROM defect_logs
        GROUP BY defect_type
        """
        with self.connection() as conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute(query)
            rows = cursor.fetchall()
            cursor.close()
        return {row["defect_type"]: int(row["count"]) for row in rows}


db = MySQLDatabase()
