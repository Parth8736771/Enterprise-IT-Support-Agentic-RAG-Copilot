from app.core.config import get_settings

settings = get_settings()

print(f"App Name: {settings.app_name}")
print(f"App Environment: {settings.app_env}")
print(f"OpenAI API Key: {settings.openai_api_key}")
print(f"Tavily API Key: {settings.tavily_api_key}")
print(f"Pinecone API Key: {settings.pinecone_api_key}")
print(f"Pinecone Index Name: {settings.pinecone_index_name}")
print(f"Pinecone Namespace: {settings.pinecone_namespace}")
print(f"Embeddings Model: {settings.embeddings_model}")
print(f"OpenAI Model: {settings.openai_model}")
print(f"Top K: {settings.top_k}")
print(f"Max Retries: {settings.max_retries}")
print(f"Admin API Key: {settings.admin_api_key}")
print(f"Audit DB Path: {settings.audit_db_path}")
print(f"Uploads Directory: {settings.uploads_dir}")
print(f"Sample Knowledge Base Directory: {settings.sample_kb_dir}")