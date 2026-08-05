"""로컬 sentence-transformers 임베딩. Chroma의 EmbeddingFunction 인터페이스를 구현한다.

주의: SentenceTransformer를 기본(device 미지정)으로 로드하면 macOS에서 PyTorch의 MPS(GPU)
백엔드를 사용하는데, MPS 커널 디스패치는 여러 스레드에서 동시에 encode()를 호출하면
스레드 안전하지 않아 크래시/행(hang)이 발생한다. Supervisor가 여러 도메인 에이전트를
ThreadPoolExecutor로 병렬 실행하므로, 반드시 device="cpu"로 고정하고 락으로 직렬화한다.
"""
import threading

from chromadb.api.types import EmbeddingFunction
from sentence_transformers import SentenceTransformer

from . import config

_model = None
_model_lock = threading.Lock()
_encode_lock = threading.Lock()


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
    return _model


class LocalEmbeddingFunction(EmbeddingFunction):
    """chromadb의 EmbeddingFunction 프로토콜 구현체. embed_query는 기본적으로 __call__을 재사용한다."""

    def __init__(self):
        pass

    def __call__(self, input):
        model = _get_model()
        with _encode_lock:
            vectors = model.encode(list(input), normalize_embeddings=True)
        return vectors.tolist()

    @staticmethod
    def name() -> str:
        return f"sentence-transformers::{config.EMBEDDING_MODEL}"
