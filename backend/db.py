import io
import os
import joblib
import psycopg2
from psycopg2.extras import RealDictCursor

DATABASE_URL = os.environ.get("DATABASE_URL", "")


def get_conn():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL environment variable is not set.")
    return psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)


def init_db():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id SERIAL PRIMARY KEY,
                    text TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    probabilities JSONB NOT NULL,
                    model_version TEXT NOT NULL,
                    reviewed BOOLEAN NOT NULL DEFAULT FALSE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS corrections (
                    id SERIAL PRIMARY KEY,
                    prediction_id INTEGER REFERENCES predictions(id) ON DELETE SET NULL,
                    text TEXT NOT NULL,
                    old_label TEXT NOT NULL,
                    corrected_label TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS model_versions (
                    id SERIAL PRIMARY KEY,
                    version_name TEXT UNIQUE NOT NULL,
                    status TEXT NOT NULL,
                    corrections_used INTEGER NOT NULL,
                    total_train_rows INTEGER NOT NULL,
                    macro_f1 REAL NOT NULL,
                    per_class_f1 JSONB NOT NULL,
                    notes TEXT NOT NULL,
                    model_bytes BYTEA,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)
        conn.commit()
    finally:
        conn.close()


def serialize_model(model) -> bytes:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getvalue()


def deserialize_model(raw_bytes: bytes):
    return joblib.load(io.BytesIO(bytes(raw_bytes)))
