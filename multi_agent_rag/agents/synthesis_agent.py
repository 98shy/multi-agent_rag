"""여러 도메인 에이전트의 답변을 종합하고, 원문 근거 대비 문자열 중첩 기반 검증을 거쳐 최종 답변을 만든다.

검증 단계는 두 번째 LLM 호출 대신 어휘 중첩(lexical overlap) 휴리스틱을 사용한다.
1.5B 모델은 "초안 작성 + 검증 + 재작성"을 한 번에 요구하는 다단계 추론에서 환각/폭주가
심해지므로, 검증은 결정론적 문자열 매칭으로 대체해 안정성을 확보한다.
"""
import re
from dataclasses import dataclass, field

from ..llm import OllamaLLM
from .base import AgentResult

_SYNTHESIS_SYSTEM_PROMPT = (
    "당신은 선박 손상통제(Damage Control) 대응 방안을 종합하는 QA 담당자입니다. "
    "규정(regulation), 사례(case), 절차(procedure) 전문가의 답변을 받아 상충되는 내용이 있는지 확인하고, "
    "하나의 실행 가능한 대응 방안으로 종합합니다. 반드시 한국어로, 마크다운 헤더나 단계 번호 목록 없이 "
    "5~7문장 이내의 간결한 서술형 문단으로만 답변하세요. 전문가 답변 사이에 실질적인 상충이 있을 때만 "
    "마지막 한 문장으로 짧게 언급하고, 상충이 없으면 언급하지 마세요."
)

_TOKEN_PATTERN = re.compile(r"[\w가-힣]+")
_MIN_TOKENS_FOR_CHECK = 4  # 이보다 토큰이 적은 문장(제목, 구분자 등)은 검증 대상에서 제외
_OVERLAP_THRESHOLD = 0.35  # 문장 토큰 중 원본 자료에 존재하는 비율이 이 값 미만이면 '근거 부족'으로 표시


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_PATTERN.findall(text) if len(t) > 1}


def _split_sentences(text: str) -> list[str]:
    # 줄바꿈 및 마침표/물음표/느낌표 뒤에서 분할하는 단순 휴리스틱
    parts = re.split(r"[\n]+|(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def build_combined_source_context(results: list[AgentResult]) -> str:
    """여러 도메인 에이전트가 검색한 원문 청크를 하나의 컨텍스트로 합친다.

    Synthesis 내부 검증뿐 아니라 evaluate.py의 LLM-judge groundedness 채점에서도 재사용한다.
    """
    lines = []
    for r in results:
        for i, chunk in enumerate(r.sources, 1):
            source = chunk["metadata"].get("source", "unknown")
            lines.append(f"[{r.domain}-{i}] (출처: {source})\n{chunk['text']}")
    return "\n\n".join(lines)


@dataclass
class SynthesisResult:
    query: str
    final_answer: str
    draft_answer: str
    verification_notes: str
    agent_results: list[AgentResult] = field(default_factory=list)


class SynthesisAgent:
    def __init__(self, llm: OllamaLLM | None = None):
        self.llm = llm or OllamaLLM()

    def synthesize(self, query: str, agent_results: list[AgentResult]) -> SynthesisResult:
        usable_results = [r for r in agent_results if r.has_context]

        if not usable_results:
            fallback = (
                "손상통제 관련 색인된 자료가 없어 신뢰도 있는 답변을 생성할 수 없습니다. "
                "규정/사례/절차 문서를 data/ 디렉토리에 추가하고 색인(ingest)한 뒤 다시 시도하세요."
            )
            return SynthesisResult(
                query=query,
                final_answer=fallback,
                draft_answer=fallback,
                verification_notes="검증 대상 없음 (검색된 자료 없음)",
                agent_results=agent_results,
            )

        draft_answer = self._draft(query, usable_results)
        source_context = build_combined_source_context(usable_results)
        verification_notes = self._verify_by_overlap(draft_answer, source_context)

        return SynthesisResult(
            query=query,
            final_answer=draft_answer,
            draft_answer=draft_answer,
            verification_notes=verification_notes,
            agent_results=agent_results,
        )

    def _draft(self, query: str, results: list[AgentResult]) -> str:
        sections = []
        for r in results:
            sections.append(f"### {r.domain} 에이전트 답변\n{r.answer}")
        combined = "\n\n".join(sections)

        user_prompt = (
            f"질의: {query}\n\n"
            f"{combined}\n\n"
            "위 전문가 답변들을 종합해 핵심만 담은 간결한 대응 방안을 작성하세요."
        )
        return self.llm.chat(_SYNTHESIS_SYSTEM_PROMPT, user_prompt)

    def _verify_by_overlap(self, draft_answer: str, source_context: str) -> str:
        """LLM 재호출 없이, 초안의 각 문장이 원본 자료와 어휘적으로 겹치는지 확인한다."""
        source_tokens = _tokenize(source_context)
        unsupported = []

        for sentence in _split_sentences(draft_answer):
            tokens = _tokenize(sentence)
            if len(tokens) < _MIN_TOKENS_FOR_CHECK:
                continue
            overlap_ratio = len(tokens & source_tokens) / len(tokens)
            if overlap_ratio < _OVERLAP_THRESHOLD:
                unsupported.append((sentence, overlap_ratio))

        if not unsupported:
            return "모든 문장이 원본 자료와 충분한 어휘적 중첩을 보입니다."

        lines = [f"원본 자료와 중첩이 낮아 근거가 부족할 수 있는 문장 {len(unsupported)}개:"]
        for sentence, ratio in unsupported:
            lines.append(f"- (중첩 {ratio:.0%}) {sentence}")
        return "\n".join(lines)
