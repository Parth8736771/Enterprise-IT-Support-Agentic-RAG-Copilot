from app.core.config import get_settings
from pathlib import Path
from app.services.ingestion import load_file, chunk_documents
from app.rag.vectorstore import add_documents

docs = load_file(Path("data/sample_kb/company_it_handbook.md"))

# print(docs)
chunked_docs = chunk_documents(docs)

print(f"Loaded {len(docs)} documents and chunked into {len(chunked_docs)} chunks.")

print("Adding.. Documents to the vector store.")

add_documents(chunked_docs)

print("Added Documents to the vector store.")
