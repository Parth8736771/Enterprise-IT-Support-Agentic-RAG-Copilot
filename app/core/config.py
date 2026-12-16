from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

print(f"BASE_DIR: {BASE_DIR}")

class Settings(BaseSettings):
    app_name: str = "Enterprise IT Support Agentic RAG Copilot"
    app_env: str = "development"
    openai_api_key: str = ""
    # groq_api_key: str = ""
    tavily_api_key: str = ""
    pinecone_api_key: str = ""
    pinecone_index_name: str = ""
    pinecone_namespace: str = ""

    pgvector_host: str = "localhost"
    pgvector_port: int = 5432
    pgvector_database: str = "agentic_rag"
    pgvector_user: str = "postgres"
    pgvector_password: str = "Kanha123"
    pgvector_collection: str = "agentic_rag_documents"

    embeddings_model: str = "all-MiniLM-L6-v2"

    openai_model: str = "gpt-4o-mini"
    # groq_model: str = "openai/gpt-oss-20b"
    top_k: int = 4
    max_retries: int = 1
    admin_api_key: str = "change-me"
    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")
    uploads_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")

    huggingfacehub_api_token: str = ""
    huggingface_model: str = "HuggingFaceH4/zephyr-7b-beta"

    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")



@lru_cache()
def get_settings() -> Settings:
    return Settings()