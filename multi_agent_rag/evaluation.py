"""최종 답변(prediction) 대 정답(reference)에 대한 F1 / BERTScore 계산.

EM/ROUGE/BLEU는 자유 서술형 답변(이 태스크의 출력 형태)에서 구조적으로 거의 항상 0에
가깝게 나와 신호가 없어 제외했다. F1(토큰 중첩)과 BERTScore(의미 유사도)만 자동 지표로
쓰고, 실무 정확성 판단은 evaluate.py --judge(LLM-judge)로 보완한다.

파이프라인 결과물은 한국어로 생성되므로(agents/*.py의 시스템 프롬프트 참고), reference(정답)도
한국어로 작성해야 지표 비교가 의미가 있다. BERTScore는 lang="ko"일 때 다국어 모델
(bert-base-multilingual-cased)로 자동 대체된다.
"""
import re
import string
from collections import Counter
from dataclasses import asdict, dataclass

from bert_score import score as bert_score_fn

_ARTICLES = {"a", "an", "the"}


@dataclass
class MetricResult:
    f1: float
    bertscore_precision: float
    bertscore_recall: float
    bertscore_f1: float

    def as_dict(self) -> dict:
        return asdict(self)


def _normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    tokens = [t for t in text.split() if t not in _ARTICLES]
    return " ".join(tokens)


def _tokenize(text: str) -> list[str]:
    normalized = _normalize_answer(text)
    return re.findall(r"[\w가-힣]+", normalized)


def compute_f1(prediction: str, reference: str) -> float:
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_bertscore(predictions: list[str], references: list[str], lang: str = "ko") -> tuple[list[float], list[float], list[float]]:
    """배치 단위로 계산해야 효율적이므로 리스트를 받는다. 반환: (precision, recall, f1) 리스트."""
    precision, recall, f1 = bert_score_fn(predictions, references, lang=lang, verbose=False)
    return precision.tolist(), recall.tolist(), f1.tolist()


def evaluate_pairs(predictions: list[str], references: list[str], lang: str = "ko") -> list[MetricResult]:
    """prediction/reference 쌍 목록에 대해 F1/BERTScore를 계산한다."""
    if len(predictions) != len(references):
        raise ValueError("predictions와 references의 길이가 같아야 합니다.")
    if not predictions:
        return []

    bert_p, bert_r, bert_f1 = compute_bertscore(predictions, references, lang=lang)

    results = []
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        results.append(
            MetricResult(
                f1=compute_f1(pred, ref),
                bertscore_precision=bert_p[i],
                bertscore_recall=bert_r[i],
                bertscore_f1=bert_f1[i],
            )
        )
    return results


def average_metrics(results: list[MetricResult]) -> dict:
    if not results:
        return {}
    keys = results[0].as_dict().keys()
    return {key: sum(getattr(r, key) for r in results) / len(results) for key in keys}
