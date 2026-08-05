"""도메인 RAG 에이전트 공통 베이스: 검색 -> 컨텍스트 구성 -> LLM 생성."""
from dataclasses import dataclass, field

from .. import config
from ..llm import OllamaLLM
from ..vectorstore import DomainVectorStore


@dataclass
class AgentResult:
    domain: str
    answer: str
    sources: list[dict] = field(default_factory=list)
    has_context: bool = True


class BaseRAGAgent:
    domain: str = ""
    system_prompt: str = ""

    def __init__(self, llm: OllamaLLM | None = None, top_k: int = config.RETRIEVAL_TOP_K):
        if not self.domain:
            raise ValueError("서브클래스는 domain을 지정해야 합니다.")
        self.store = DomainVectorStore(self.domain)
        self.llm = llm or OllamaLLM()
        self.top_k = top_k

    def retrieve(self, query: str) -> list[dict]:
        return self.store.query(query, top_k=self.top_k)

    def _build_context(self, chunks: list[dict]) -> str:
        lines = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk["metadata"].get("source", "unknown")
            detail = chunk["metadata"].get("case_id") or chunk["metadata"].get("location")
            label = f"{source} / {detail}" if detail else source
            lines.append(f"[{i}] (출처: {label})\n{chunk['text']}")
        return "\n\n".join(lines)

    def run(self, query: str) -> AgentResult:
        chunks = self.retrieve(query)
        if not chunks:
            return AgentResult(
                domain=self.domain,
                answer="관련 자료가 색인되어 있지 않아 이 관점에서는 답변할 수 없습니다.",
                sources=[],
                has_context=False,
            )

        context = self._build_context(chunks)
        user_prompt = (
            f"다음은 검색된 참고 자료입니다:\n\n{context}\n\n"
            f"질문: {query}\n\n"
            "위 참고 자료에 근거해서만 한국어로 답변하세요. 자료에 없는 내용은 추측하지 말고 "
            "'자료에서 확인할 수 없음'이라고 명시하세요. 인용할 때는 출처 파일명이나 사건번호를 "
            "직접 풀어 쓰지 말고 반드시 [1], [2]처럼 자료 번호로만 표시하세요. "
            "제목, 소제목, 마크다운 헤더(###) 없이 3~5문장 이내의 간결한 서술형 문단으로만 답변하세요."
        )
        answer = self.llm.chat(self.system_prompt, user_prompt)
        return AgentResult(domain=self.domain, answer=answer, sources=chunks, has_context=True)
