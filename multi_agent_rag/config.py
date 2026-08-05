"""전역 설정. 온디바이스 실행을 전제로 로컬 Ollama 서버와 로컬 임베딩 모델만 사용한다."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- LLM (Ollama) ---
OLLAMA_HOST = "http://localhost:11434"
# 개별 도메인 에이전트(regulation/case/procedure): 단일 컨텍스트 QA만 하므로 1.5B로 충분
OLLAMA_MODEL = "qwen2.5:1.5b"
# Synthesis 에이전트: 여러 에이전트 답변을 종합하는 다단계 추론이 필요해 더 큰 모델을 사용
SYNTHESIS_MODEL = "qwen2.5:3b"
# LLM-judge(evaluate.py --judge): 생성에 쓴 Qwen 계열과 다른 패밀리를 써서 self-preference bias를 피한다.
# 로컬 llama3:8b는 크레덴셜 없이 바로 쓸 수 있지만 판정 신뢰도(특히 도메인 정확성 채점)는
# API 모델이 명확히 더 낫다. --judge-backend api로 실행하면 OPENAI_JUDGE_MODEL을 쓴다.
JUDGE_MODEL = "llama3:8b"
OPENAI_JUDGE_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.2

# --- 임베딩 (로컬 sentence-transformers) ---
# 한국어 문서(KR 규정/KMST 재결서) 검색 품질을 위한 한국어 특화 경량 모델
EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"

# --- 벡터스토어 (Chroma, 로컬 파일 기반) ---
CHROMA_PERSIST_DIR = str(PROJECT_ROOT / "chroma_db")

# 도메인별 컬렉션 이름 및 원문 데이터 디렉토리
DOMAINS = {
    "regulation": {
        "collection": "regulation",
        "data_dir": str(PROJECT_ROOT / "data" / "regulation"),
        "description": "KR(선급) 규정 등 손상통제 관련 규정 문서",
    },
    "case": {
        "collection": "case",
        "data_dir": str(PROJECT_ROOT / "data" / "case"),
        "description": "KMST(해양안전심판원) 재결서 및 해양사고 사례",
    },
    "procedure": {
        "collection": "procedure",
        "data_dir": str(PROJECT_ROOT / "data" / "procedure"),
        "description": "손상통제 표준 대응절차 및 체크리스트",
    },
}

# --- 검색 파라미터 ---
RETRIEVAL_TOP_K = 4
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
