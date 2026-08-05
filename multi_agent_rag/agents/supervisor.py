"""질의를 분석해 어떤 하위 에이전트(regulation/case/procedure)를 호출할지 결정한다."""
import json
import re

from .. import config
from ..llm import OllamaLLM

_SYSTEM_PROMPT = (
    "당신은 선박 손상통제(Damage Control) 대응 방안 추천 시스템의 라우팅 담당자입니다. "
    "사용자 질의를 분석해 아래 세 전문 에이전트 중 어떤 에이전트를 호출해야 하는지 결정합니다.\n"
    "- regulation: KR(선급) 규정 등 공식 규정/기준이 필요한 경우\n"
    "- case: 유사한 과거 해양사고 사례나 심판원 재결 내용이 필요한 경우\n"
    "- procedure: 상황별 표준 대응절차/체크리스트가 필요한 경우\n"
    "손상통제 대응 방안 추천 질의는 대체로 세 관점 모두가 유용하므로, 명백히 무관한 경우가 아니면 "
    "가능한 한 관련된 에이전트를 폭넓게 선택하세요.\n"
    '반드시 JSON만 출력하세요. 형식: {"agents": ["regulation", "case", "procedure"]}'
)


class SupervisorAgent:
    def __init__(self, llm: OllamaLLM | None = None):
        self.llm = llm or OllamaLLM()

    def route(self, query: str) -> list[str]:
        raw = self.llm.chat(_SYSTEM_PROMPT, f"질의: {query}")
        agents = self._parse(raw)
        if not agents:
            # 파싱 실패 시 안전하게 전체 에이전트 호출 (손상통제 도메인 기본 전제)
            return list(config.DOMAINS.keys())
        return agents

    @staticmethod
    def _parse(raw: str) -> list[str]:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
        agents = data.get("agents", [])
        return [a for a in agents if a in config.DOMAINS]
