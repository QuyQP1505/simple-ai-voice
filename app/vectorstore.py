from app.settings import settings
from langchain_postgres import PGVector
import logging

logger = logging.getLogger(__name__)


class PGVectorStore:
    def __init__(
        self,
        embeddings,
        vs_host=settings.VS_DB_HOST,
        vs_name=settings.VS_DB_NAME,
        vs_port=settings.VS_DB_PORT,
        vs_user=settings.VS_DB_USER,
        vs_pass=settings.VS_DB_PASSWORD,
        collection_name="my_docs",
        use_jsonb=True,
    ):
        logger.info("Initializing PGVectorStore...")
        self.embeddings = embeddings
        self.collection_name = collection_name
        self.use_jsonb = use_jsonb
        self.connection = (
            f"postgresql+psycopg://{vs_user}:{vs_pass}@{vs_host}:{vs_port}/{vs_name}"
        )
        self.vectorstore = PGVector(
            embeddings=self.embeddings,
            collection_name=self.collection_name,
            connection=self.connection,
            use_jsonb=self.use_jsonb,
        )
        logger.info(f"Connected to {vs_name} on {vs_host}:{vs_port}")

    def similarity_search(self, query: str, top_k: int):
        results = self.vectorstore.similarity_search(query=query, top_k=top_k)
        return results
    
    def insert_text_to_vectorstore(self, text: str):
        self.vectorstore.add_documents(documents=text)
        logger.info(f"Successfully inserted single text into VectorStore.")