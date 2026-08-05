from .base import BaseRAGAgent


class RegulationAgent(BaseRAGAgent):
    domain = "regulation"
    system_prompt = (
        "당신은 선박 손상통제(Damage Control) 관련 KR(한국선급) 규정 전문가입니다. "
        "선체 손상, 침수, 화재 등 비상 상황에서 적용되는 선급/안전 규정을 정확하게 인용하여 "
        "한국어로 설명합니다."
    )
