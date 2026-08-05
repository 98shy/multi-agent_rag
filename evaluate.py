"""파이프라인 최종 답변을 정답(reference)과 비교해 F1/BERTScore를 계산하고,
--judge 지정 시 LLM-judge(Groundedness/Technical Correctness/Actionability)도 함께 채점한다.

데이터셋 형식 (JSON, list of objects):
    [{"query": "...", "reference": "..."}, ...]
eval/dataset.example.json 참고. 실제 평가 시에는 eval/dataset.json을 만들어 사용하세요.

사용 예:
    python evaluate.py --dataset eval/dataset.json
    python evaluate.py --dataset eval/dataset.json --judge --output eval/results.json
    python evaluate.py --dataset eval/dataset.json --judge --judge-backend api --output eval/results.json
        (--judge-backend api는 OPENAI_API_KEY 환경변수가 필요하다)
"""
import argparse
import json
from pathlib import Path

from multi_agent_rag import config
from multi_agent_rag.agents import build_combined_source_context
from multi_agent_rag.evaluation import average_metrics, evaluate_pairs
from multi_agent_rag.judge import LLMJudge
from multi_agent_rag.pipeline import DamageControlPipeline


def load_dataset(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("데이터셋은 {'query', 'reference'} 객체의 리스트여야 합니다.")
    return data


def _average_judge_scores(judge_scores: list) -> dict:
    axes = ["groundedness", "technical_correctness", "actionability", "overall"]
    averages = {}
    for axis in axes:
        values = [getattr(j, axis) for j in judge_scores if getattr(j, axis) is not None]
        averages[axis] = sum(values) / len(values) if values else None
    parse_errors = sum(1 for j in judge_scores if j.parse_error)
    if parse_errors:
        averages["parse_errors"] = parse_errors
    return averages


def main():
    parser = argparse.ArgumentParser(description="파이프라인 답변 품질 평가 (F1/BERTScore [+ LLM-judge])")
    parser.add_argument("--dataset", required=True, help="query/reference 쌍이 담긴 JSON 파일 경로")
    parser.add_argument("--output", help="지표 결과를 저장할 JSON 파일 경로 (선택)")
    parser.add_argument("--bertscore-lang", default="ko", help="BERTScore 언어 코드 (기본: ko)")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="LLM-judge(Groundedness/Technical Correctness/Actionability)도 함께 채점",
    )
    parser.add_argument(
        "--judge-backend",
        choices=["local", "api"],
        default="local",
        help="local=Ollama의 config.JUDGE_MODEL(llama3:8b) / api=OpenAI config.OPENAI_JUDGE_MODEL (기본: local)",
    )
    args = parser.parse_args()

    items = load_dataset(args.dataset)
    if not items:
        print("[evaluate] 데이터셋이 비어 있습니다.")
        return

    pipeline = DamageControlPipeline()
    judge_model_label = config.JUDGE_MODEL
    judge = None
    if args.judge:
        if args.judge_backend == "api":
            from multi_agent_rag.openai_llm import OpenAIChatLLM

            judge_model_label = f"{config.OPENAI_JUDGE_MODEL} (API)"
            judge = LLMJudge(llm=OpenAIChatLLM())
        else:
            judge = LLMJudge()

    predictions, references, queries, judge_scores = [], [], [], []
    for item in items:
        query, reference = item["query"], item["reference"]
        print(f"[evaluate] 실행 중: {query!r}")
        trace = pipeline.run(query)
        answer = trace.synthesis.final_answer
        predictions.append(answer)
        references.append(reference)
        queries.append(query)

        if judge is not None:
            source_context = build_combined_source_context(
                [r for r in trace.agent_results if r.has_context]
            )
            judge_scores.append(judge.judge(query, answer, source_context, reference))

    results = evaluate_pairs(predictions, references, lang=args.bertscore_lang)
    averages = average_metrics(results)

    per_item = [
        {"query": q, "prediction": p, "reference": r, "metrics": m.as_dict()}
        for q, p, r, m in zip(queries, predictions, references, results)
    ]
    if judge_scores:
        for entry, j in zip(per_item, judge_scores):
            entry["judge"] = j.as_dict()

    report = {"per_item": per_item, "average": averages}
    if judge_scores:
        report["judge_average"] = _average_judge_scores(judge_scores)

    print("\n=== 평균 지표 (자동) ===")
    for key, value in averages.items():
        print(f"{key}: {value:.4f}")

    if judge_scores:
        print(f"\n=== LLM-judge 평균 ({judge_model_label}) ===")
        for key, value in report["judge_average"].items():
            print(f"{key}: {value}")

    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[evaluate] 결과를 저장했습니다: {args.output}")


if __name__ == "__main__":
    main()
