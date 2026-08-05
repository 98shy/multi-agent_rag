"""LLM-as-judge: Groundedness / Technical Correctness / Actionability 3축 평가.

생성(Qwen 계열)과 다른 모델 패밀리를 판정자로 써서 self-preference bias를 피한다.
기본값은 크레덴셜 없이 바로 쓸 수 있는 로컬 llama3:8b이지만, 판정 신뢰도(특히
도메인 기술적 정확성 채점)는 Claude/GPT-4급 API 모델이 명확히 더 낫다 — 온디바이스
제약은 실제 서빙 파이프라인에만 해당하고, 오프라인 평가 도구에는 적용되지 않으므로
API judge로 바꾸는 것도 아키텍처상 문제없다. config.JUDGE_MODEL만 바꾸면 다른 로컬
Ollama 모델로 즉시 교체 가능하다.
"""
import json
import re
from dataclasses import asdict, dataclass

from . import config
from .llm import OllamaLLM


def _try_repair_truncated_json(text: str) -> dict | None:
    """출력 길이 제한으로 JSON이 중간에 잘린 경우, 안 닫힌 중괄호를 채워 복구를 시도한다."""
    depth = 0
    in_string = False
    escape = False
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1

    if depth <= 0:
        return None

    candidate = text.rstrip()
    if in_string:
        candidate += '"'
    candidate += "}" * depth

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None

_JUDGE_SYSTEM_PROMPT = (
    "당신은 선박 손상통제 대응 방안 추천 시스템의 답변 품질을 채점하는 독립적인 심사자입니다. "
    "생성에 사용된 모델과 무관하게, 아래 세 가지 기준으로만 냉정하게 채점하세요.\n\n"
    "1) groundedness: 답변의 주장들이 '검색된 원문 자료'에 실제로 근거하는가. "
    "자료에 없는 내용을 지어냈다면 낮은 점수를 주세요.\n"
    "2) technical_correctness: 언급된 장비/절차/규정이 선박 손상통제 실무 관점에서 "
    "타당하고 정확한가 (예: 고정식 소화설비와 휴대용 소화기를 혼동하지 않는가).\n"
    "3) actionability: 실제로 실행 가능한 구체적 지시인가, 아니면 원론적이고 "
    "막연한 이야기뿐인가.\n\n"
    "각 기준을 1~5점(5가 최고)으로 채점하고, reason은 한국어로 20단어 이내 한 문장으로 짧게 쓰세요. "
    "반드시 JSON만 출력하고, JSON을 끝까지 완결해서 닫으세요. 다른 텍스트를 붙이지 마세요."
)

_JSON_SCHEMA_HINT = (
    '{"groundedness": {"score": 1-5, "reason": "..."}, '
    '"technical_correctness": {"score": 1-5, "reason": "..."}, '
    '"actionability": {"score": 1-5, "reason": "..."}}'
)


@dataclass
class JudgeScore:
    groundedness: float | None
    groundedness_reason: str
    technical_correctness: float | None
    technical_correctness_reason: str
    actionability: float | None
    actionability_reason: str
    overall: float | None
    parse_error: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class LLMJudge:
    """judge에 넘기는 llm은 .chat(system_prompt, user_prompt, num_predict) -> str만 있으면 된다.
    OllamaLLM(로컬)과 OpenAIChatLLM(API) 모두 동일 인터페이스라 백엔드만 바꿔 끼울 수 있다."""

    def __init__(self, llm=None):
        self.llm = llm or OllamaLLM(model=config.JUDGE_MODEL)

    def judge(self, query: str, answer: str, source_context: str, reference: str = "") -> JudgeScore:
        reference_block = f"\n\n[참고용 정답(있는 경우)]\n{reference}" if reference else ""
        user_prompt = (
            f"[질의]\n{query}\n\n"
            f"[검색된 원문 자료]\n{source_context}\n\n"
            f"[평가 대상 답변]\n{answer}"
            f"{reference_block}\n\n"
            f"다음 JSON 형식으로만 답하세요:\n{_JSON_SCHEMA_HINT}"
        )
        raw = self.llm.chat(_JUDGE_SYSTEM_PROMPT, user_prompt, num_predict=800)
        return self._parse(raw)

    @staticmethod
    def _parse(raw: str) -> JudgeScore:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return JudgeScore(None, "", None, "", None, "", None, parse_error=raw.strip()[:300])

        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = _try_repair_truncated_json(match.group(0))
            if data is None:
                return JudgeScore(None, "", None, "", None, "", None, parse_error=raw.strip()[:300])

        def axis(name: str) -> tuple[float | None, str]:
            entry = data.get(name) or {}
            score = entry.get("score")
            try:
                score = float(score)
            except (TypeError, ValueError):
                score = None
            return score, str(entry.get("reason", ""))

        g_score, g_reason = axis("groundedness")
        t_score, t_reason = axis("technical_correctness")
        a_score, a_reason = axis("actionability")

        scores = [s for s in (g_score, t_score, a_score) if s is not None]
        overall = sum(scores) / len(scores) if scores else None

        return JudgeScore(
            groundedness=g_score,
            groundedness_reason=g_reason,
            technical_correctness=t_score,
            technical_correctness_reason=t_reason,
            actionability=a_score,
            actionability_reason=a_reason,
            overall=overall,
        )
