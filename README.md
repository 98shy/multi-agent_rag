# 손상통제 대응 방안 추천 멀티 에이전트 RAG

Supervisor → (Regulation / Case / Procedure Agent, 병렬) → Synthesis(종합 + 검증) 구조의
온디바이스 멀티 에이전트 RAG 파이프라인.

## 설치

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# LLM
ollama pull qwen2.5:1.5b   # 개별 도메인 에이전트(regulation/case/procedure)
ollama pull qwen2.5:3b     # Synthesis 에이전트 (다단계 종합·추론에 더 큰 모델 사용)
ollama pull llama3:8b      # LLM-judge (evaluate.py --judge, 생성 모델과 다른 패밀리)
```

임베딩 모델(`jhgan/ko-sroberta-multitask`)과 BERTScore용 모델은 최초 실행 시 Hugging Face에서
자동 다운로드됩니다.

## 데이터 색인

도메인별 PDF/TXT 파일을 `data/regulation`, `data/case`, `data/procedure`에 넣고 색인합니다.

```bash
.venv/bin/python -m multi_agent_rag.ingest --domain case --path data/case
```

## 실행

```bash
.venv/bin/python cli.py                                 # 대화형 모드
.venv/bin/python cli.py -q "화재 발생 시 초기 대응 절차는?" --verbose
```

## 평가 (F1 / BERTScore [+ LLM-judge])

`eval/dataset.example.json`을 참고해 `eval/dataset.json`에 `{"query", "reference"}` 쌍을 작성한 뒤:

```bash
.venv/bin/python evaluate.py --dataset eval/dataset.json --output eval/results.json

# LLM-judge(Groundedness/Technical Correctness/Actionability)까지 함께 채점
.venv/bin/python evaluate.py --dataset eval/dataset.json --judge --output eval/results.json
```

파이프라인 답변은 한국어로 생성되므로, 지표 비교가 의미 있으려면 `reference`도 한국어로 작성하세요.
BERTScore는 기본적으로 `--bertscore-lang ko`로 다국어 모델(bert-base-multilingual-cased)을 사용합니다.

EM/ROUGE/BLEU 같은 n-gram 지표는 이 태스크(자유 서술형 답변)에서 구조적으로 낮게 나오기 쉬워 신호가
없다고 판단해 제외했다. BERTScore F1과 토큰 F1을 주요 자동 지표로, `--judge`를 실무 정확성 판단의
보조 지표로 쓰는 것을 권장한다. LLM-judge는 생성 모델(Qwen 계열)과 다른 패밀리(`llama3:8b`)를
써서 self-preference bias를 피했지만, 로컬 8B 모델의 판정 신뢰도에는 한계가 있다 — 판정
결과를 엄격한 합격선으로 쓰기보다 방향성 참고용으로 쓰고, 신뢰도가 중요하면 `config.JUDGE_MODEL`을
API 기반 모델로 교체하는 것을 고려하라(평가는 오프라인 개발 도구이므로 API 사용이 서빙
파이프라인의 온디바이스 원칙을 해치지 않는다).
