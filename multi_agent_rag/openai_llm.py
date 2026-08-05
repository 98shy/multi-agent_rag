"""OpenAI API 기반 LLM 클라이언트. OllamaLLM과 동일한 .chat() 인터페이스를 제공해
LLMJudge 등에서 백엔드만 바꿔 끼울 수 있게 한다.

평가(evaluate.py)는 오프라인 개발 도구이므로 API를 쓴다고 해서 서빙 파이프라인의
온디바이스 원칙이 훼손되지 않는다. OPENAI_API_KEY 환경변수가 필요하다.
"""
from openai import OpenAI

from . import config


class OpenAIChatLLM:
    def __init__(self, model: str = config.OPENAI_JUDGE_MODEL, temperature: float = config.LLM_TEMPERATURE):
        self.model = model
        self.temperature = temperature
        self._client = OpenAI()  # OPENAI_API_KEY 환경변수를 자동으로 읽음

    def chat(self, system_prompt: str, user_prompt: str, num_predict: int = 400) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=num_predict,
        )
        return (response.choices[0].message.content or "").strip()
