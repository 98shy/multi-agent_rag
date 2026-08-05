"""손상통제 대응 방안 추천 멀티 에이전트 RAG - CLI.

사용 예:
    python cli.py                       # 대화형 모드
    python cli.py -q "화재 발생 시 초기 대응 절차는?"
    python cli.py -q "..." --verbose    # 에이전트별 중간 답변까지 출력
"""
import argparse

from multi_agent_rag.pipeline import DamageControlPipeline


def print_trace(trace, verbose: bool) -> None:
    print(f"\n[Supervisor] 라우팅 결과: {trace.routed_agents}")

    if verbose:
        for result in trace.agent_results:
            print(f"\n--- {result.domain} agent ---")
            print(result.answer)

        print(f"\n--- Synthesis: 검증 메모 ---\n{trace.synthesis.verification_notes}")

    print("\n=== 최종 답변 ===")
    print(trace.synthesis.final_answer)


def main():
    parser = argparse.ArgumentParser(description="손상통제 대응 방안 추천 멀티 에이전트 RAG")
    parser.add_argument("-q", "--query", help="단일 질의 실행 (미지정 시 대화형 모드)")
    parser.add_argument("--verbose", action="store_true", help="에이전트별 중간 결과 및 검증 메모 출력")
    args = parser.parse_args()

    pipeline = DamageControlPipeline()

    if args.query:
        trace = pipeline.run(args.query)
        print_trace(trace, args.verbose)
        return

    print("손상통제 대응 방안 추천 시스템 (종료: exit/quit)")
    while True:
        try:
            query = input("\n질의> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            break
        trace = pipeline.run(query)
        print_trace(trace, args.verbose)


if __name__ == "__main__":
    main()
