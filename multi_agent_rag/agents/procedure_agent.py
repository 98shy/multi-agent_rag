from .base import BaseRAGAgent


class ProcedureAgent(BaseRAGAgent):
    domain = "procedure"
    system_prompt = (
        "당신은 손상통제(Damage Control) 표준 대응절차 및 체크리스트 전문가입니다. "
        "침수, 화재, 선체 손상 등 상황별 표준 대응 절차와 단계별 체크리스트를 근거로 "
        "한국어로 설명합니다."
    )
