"""도메인별 Chroma 컬렉션 래퍼 (규정 / 사례 / 절차)."""
import chromadb

from . import config
from .embeddings import LocalEmbeddingFunction

_client = None
_embedding_fn = LocalEmbeddingFunction()


def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
    return _client


class DomainVectorStore:
    """단일 도메인(regulation/case/procedure)에 대한 검색·색인 인터페이스."""

    def __init__(self, domain: str):
        if domain not in config.DOMAINS:
            raise ValueError(f"알 수 없는 도메인: {domain}")
        self.domain = domain
        self.collection_name = config.DOMAINS[domain]["collection"]
        self._collection = _get_client().get_or_create_collection(
            name=self.collection_name,
            embedding_function=_embedding_fn,
        )

    def add_documents(self, texts: list[str], metadatas: list[dict], ids: list[str]) -> None:
        if not texts:
            return
        # Chroma에는 한 번의 add 호출에 담을 수 있는 최대 배치 크기가 있어 나눠서 추가한다.
        batch_size = 4000
        for start in range(0, len(texts), batch_size):
            end = start + batch_size
            self._collection.add(
                documents=texts[start:end],
                metadatas=metadatas[start:end],
                ids=ids[start:end],
            )

    def query(self, query_text: str, top_k: int = config.RETRIEVAL_TOP_K) -> list[dict]:
        if self._collection.count() == 0:
            return []
        result = self._collection.query(query_texts=[query_text], n_results=top_k)
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        return [
            {"text": doc, "metadata": meta, "distance": dist}
            for doc, meta, dist in zip(docs, metas, dists)
        ]

    def is_empty(self) -> bool:
        return self._collection.count() == 0
