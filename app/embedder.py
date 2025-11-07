import os
import logging
from typing import List
from typing import Any, Dict, List, Optional
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class SentenceTransformerEmbeddingLoader:
    def __init__(
        self,
        model_name_or_path: str,
        model_kwargs: Optional[Dict[str, Any]] = None,
        encode_kwargs: Optional[Dict[str, Any]] = None,
        query_encode_kwargs: Optional[Dict[str, Any]] = None,
        multi_process: bool = False,
        show_progress: bool = False
    ):
        self.model_name_or_path = model_name_or_path
        self.model_kwargs = model_kwargs or {}
        self.encode_kwargs = encode_kwargs or {}
        self.query_encode_kwargs = query_encode_kwargs or {}
        self.multi_process = multi_process
        self.show_progress = show_progress
        self.model = self._load_model()

    def _load_model(self) -> SentenceTransformer:
        """Load SentenceTransformer model from local folder or HuggingFace hub."""
        if not (os.path.exists(self.model_name_or_path) or "sentence-transformers" in self.model_name_or_path):
            raise ValueError(
                f"Model path/name '{self.model_name_or_path}' is invalid or does not exist.")
        try:
            model = SentenceTransformer(
                self.model_name_or_path, **self.model_kwargs)
            logger.info(
                f"Loaded SentenceTransformer model: {self.model_name_or_path}")
            return model
        except Exception as e:
            logger.exception(
                f"Failed to load model '{self.model_name_or_path}': {e}")
            raise

    def _embed(self, texts: List[str], encode_kwargs: Dict[str, Any]) -> List[List[float]]:
        """Internal helper for generating embeddings."""
        if not texts:
            logger.warning("No texts provided for embedding.")
            return []

        texts = [t.replace("\n", " ") for t in texts]
        try:
            if self.multi_process:
                pool = self.model.start_multi_process_pool()
                embeddings = self.model.encode_multi_process(texts, pool)
                self.model.stop_multi_process_pool(pool)
            else:
                embeddings = self.model.encode(
                    texts,
                    show_progress_bar=self.show_progress,
                    **encode_kwargs
                )
            if isinstance(embeddings, list):
                return [list(map(float, emb)) for emb in embeddings]

            return embeddings.tolist()
        except Exception as e:
            logger.exception(f"Embedding generation failed: {e}")
            raise

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for documents."""
        return self._embed(texts, self.encode_kwargs)

    def embed_query(self, text: str) -> List[float]:
        """Generate embedding for a single query."""
        kwargs = self.query_encode_kwargs or self.encode_kwargs
        return self._embed([text], kwargs)[0]