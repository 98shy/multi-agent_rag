"""Ollama 기반 로컬 LLM 클라이언트."""
import ollama

from . import config


class OllamaLLM:
    def __init__(self, model: str = config.OLLAMA_MODEL, temperature: float = config.LLM_TEMPERATURE):
        self.model = model
        self.temperature = temperature
        self._client = ollama.Client(host=config.OLLAMA_HOST)

    def chat(self, system_prompt: str, user_prompt: str, num_predict: int = 400) -> str:
        response = self._client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={
                "temperature": self.temperature,
                # 소형 모델(1.5B)이 같은 문장을 반복 생성하는 것을 막기 위한 억제 옵션
                "repeat_penalty": 1.3,
                "repeat_last_n": 256,
                "num_predict": num_predict,  # 기본값은 간결한 답변(3~7문장) 유도를 위한 상한
            },
        )
        return response["message"]["content"].strip()
