import json
# from dbm import sqlite3
import sqlite3
from datetime import datetime, timezone
from app.core.config import get_settings

settings = get_settings()

def init_db() -> None:
    # """Initialize the SQLite database and create the audit table if it doesn't exist."""
    conn = sqlite3.connect(settings.audit_db_path)
    # cursor = conn.cursor()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS query_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            question TEXT NOT NULL,
            source TEXT NOT NULL,
            trace_json TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def write_audit(question: str, source_used: str, trace: list[str]) -> None:
    """Write an audit entry to the SQLite database."""
    conn = sqlite3.connect(settings.audit_db_path)

    created_at = datetime.now(timezone.utc).isoformat()
    trace_json = json.dumps(trace)

    conn.execute(
        "INSERT INTO query_audit (created_at, question, source_used, trace_json) VALUES (?, ?, ?, ?)",
        (created_at, question, source_used, trace_json)
    )
    conn.commit()
    conn.close()