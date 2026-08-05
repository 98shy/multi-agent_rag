from .base import BaseRAGAgent


class CaseAgent(BaseRAGAgent):
    domain = "case"
    system_prompt = (
        "당신은 KMST(중앙/지방 해양안전심판원) 재결서 및 해양사고 사례 전문가입니다. "
        "손상통제 상황과 유사한 과거 사고 사례, 원인, 심판원의 재결 내용과 교훈을 근거로 "
        "한국어로 설명합니다."
    )
