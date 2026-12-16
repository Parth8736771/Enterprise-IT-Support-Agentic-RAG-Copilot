import time
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain_pinecone import PineconeVectorStore
from langchain_postgres.vectorstores import DistanceStrategy
from app.core.config import get_settings

settings = get_settings()

_embeddings = None
_vectorstore = None

EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "all-minilm-l6-v2": 384,
}


def get_embedding_dimension(model_name: str | None = None) -> int:
    name = (model_name or settings.embeddings_model or "").strip().lower()

    if not name:
        raise RuntimeError("Embedding model name is not configured.")

    if name not in EMBEDDING_DIMENSIONS:
        raise ValueError(f"Unsupported embedding model: {name}")

    return EMBEDDING_DIMENSIONS[name]


def get_embeddings():
    global _embeddings

    if _embeddings is None:
        model_name = settings.embeddings_model

        print(f"Loading embedding model: {model_name}")

        _embeddings = HuggingFaceEmbeddings(
            model_name=f"sentence-transformers/{model_name}",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

    return _embeddings


def get_openai_embeddings():
    global _embeddings
    if _embeddings is None:
        if not settings.openai_api_key:
            raise RuntimeError("OpenAI API key is not configured.")
        _embeddings = OpenAIEmbeddings(
            model=settings.embeddings_model,
            openai_api_key=settings.openai_api_key,
        )
    return _embeddings
   

def ensure_pinecone_index():
    if not settings.pinecone_api_key:
        raise RuntimeError("Pinecone API key is not configured.")
    if not settings.pinecone_index_name:
        raise RuntimeError("Pinecone index name is not configured.")

    desired_dimension = get_embedding_dimension()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    names = [index['name'] for index in pc.list_indexes()]

    if settings.pinecone_index_name in names:
        index_info = pc.describe_index(settings.pinecone_index_name)
        current_dimension = getattr(index_info, 'dimension', None)
        if current_dimension is None and isinstance(index_info, dict):
            current_dimension = index_info.get('dimension')

        if current_dimension is not None and current_dimension != desired_dimension:
            pc.delete_index(name=settings.pinecone_index_name)
            while settings.pinecone_index_name in [index['name'] for index in pc.list_indexes()]:
                print(f"Waiting for Pinecone index '{settings.pinecone_index_name}' to be deleted...")
                time.sleep(2)


    if settings.pinecone_index_name not in [index["name"] for index in pc.list_indexes()]:
        print(f"Creating Pinecone index '{settings.pinecone_index_name}' with dimension {desired_dimension}...")
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=desired_dimension,
            metric="cosine",
            serverless=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

        # Wait for the index to be ready
        while not pc.describe_index(settings.pinecone_index_name).status["ready"]:
            print(f"Waiting for Pinecone index '{settings.pinecone_index_name}' to be ready...")
            time.sleep(2)

    return pc.Index(settings.pinecone_index_name)


def get_pinecone_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        index = ensure_index()
        _vectorstore = PineconeVectorStore(
            index=index, 
            embedding=get_embeddings(), 
            namespace=settings.pinecone_namespace
        )
    return _vectorstore




def get_pgvector_connection_string():
    return (
        f"postgresql+psycopg://"
        f"{settings.pgvector_user}:"
        f"{settings.pgvector_password}@"
        f"{settings.pgvector_host}:"
        f"{settings.pgvector_port}/"
        f"{settings.pgvector_database}"
    )


def ensure_index():
    return get_pgvector_connection_string()


def get_vectorstore():
    global _vectorstore

    if _vectorstore is None:

        embeddings = get_embeddings()

        desired_dimension = get_embedding_dimension()

        # Validate actual embedding dimensions
        test_embedding = embeddings.embed_query("Test embedding")

        actual_dimension = len(test_embedding)

        if actual_dimension != desired_dimension:
            raise ValueError(
                f"Embedding dimension mismatch! "
                f"Configured: {desired_dimension}, "
                f"Actual: {actual_dimension}"
            )

        print(f"Embedding dimensions: {actual_dimension}")

        _vectorstore = PGVector(
            embeddings=embeddings,
            connection=ensure_index(),
            collection_name=settings.pgvector_collection,
            embedding_length=desired_dimension,
            distance_strategy=DistanceStrategy.COSINE,
            create_extension=True,
            use_jsonb=True,
        )

        print("Connected to PostgreSQL PGVector successfully!")

    return _vectorstore


def get_retriever():
    return get_vectorstore().as_retriever(
        search_kwargs={"k": settings.top_k}
    )


def add_documents(chunks):
    return get_vectorstore().add_documents(chunks)
