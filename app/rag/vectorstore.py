import time
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy
from app.core.config import get_settings

settings = get_settings()

_embeddings = None
_vectorstore = None

EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "all-miniLM-L6-v2": 384,
}


def get_embedding_dimension(model_name: str | None = None) -> int:
    name = (model_name or settings.embeddings_model or "").strip()
    if not name:
        raise RuntimeError("Embedding model name is not configured.")

    print(f"Using embedding model: {name}")
    normalized_name = name.lower()
    if normalized_name in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[normalized_name]
    if "text-embedding-3-small" in normalized_name:
        return 1536
    if "text-embedding-3-large" in normalized_name:
        return 3072
    if "text-embedding-ada-002" in normalized_name:
        return 1536
    if "all-minilm-l6-v2" in normalized_name:
        return 384

    raise ValueError(f"Unsupported embedding model name: {model_name or settings.embeddings_model} for pinecone. " 
                     "Add the matching dimension to EMBEDDING_DIMENSIONS.")



def get_embeddings():
    global _embeddings

    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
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


def get_pgvector_connection_string() -> str:
    return (
        f"postgresql+psycopg://"
        f"{settings.pgvector_user}:"
        f"{settings.pgvector_password}@"
        f"{settings.pgvector_host}:"
        f"{settings.pgvector_port}/"
        f"{settings.pgvector_database}"
    )


def ensure_index():
    """
    Initialize PostgreSQL connection and ensure
    the pgvector extension exists.
    """

    connection_string = get_pgvector_connection_string()
    print(f"Connecting to PostgreSQL at {connection_string}...")

    return connection_string


def get_vectorstore():
    global _vectorstore

    if _vectorstore is None:
        desired_dimension = get_embedding_dimension()

        connection_string = ensure_index()

        _vectorstore = PGVector(
            embeddings=get_embeddings(),
            connection=connection_string,
            collection_name=settings.pgvector_collection,
            embedding_length=desired_dimension,
            distance_strategy=DistanceStrategy.COSINE,
            create_extension=True,
            use_jsonb=True,
        )

    return _vectorstore



def get_retriever():
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(search_kwargs={"k": settings.top_k})


def add_documents(chunks):
    vectorstore = get_vectorstore()
    return vectorstore.add_documents(chunks)