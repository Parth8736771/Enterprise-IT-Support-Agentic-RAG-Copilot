from langchain_core.documents import Document
from app.rag.vectorstore import get_retriever, add_documents


# Sample documents
documents = [
    Document(
        page_content="Python is used for artificial intelligence.",
        metadata={"source": "python.txt"}
    ),
    Document(
        page_content="Docker is used for containerization.",
        metadata={"source": "docker.txt"}
    ),
    Document(
        page_content="PostgreSQL supports vector similarity search using pgvector.",
        metadata={"source": "postgres.txt"}
    )
]

# Insert documents
ids = add_documents(documents)

print("Inserted document IDs:", ids)

# Search documents
retriever = get_retriever()

results = retriever.invoke(
    "Which database supports vector similarity search?"
)

for result in results:
    print("\nContent:", result.page_content)
    print("Metadata:", result.metadata)