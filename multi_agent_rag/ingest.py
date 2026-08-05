"""도메인 데이터 디렉토리의 PDF/텍스트/사전 청크(jsonl) 파일을 Chroma에 색인한다.

KMST 재결서 PDF 특성상, 반복되는 표지/페이지 번호(보일러플레이트)를 제거하고
"OO해심 제YYYY-NNN호" 형식의 사건 식별자를 기준으로 사건 단위 섹션을 나눈 뒤
섹션 내부를 다시 청크 크기로 분할한다.

디렉토리에 `chunks_meta.jsonl`(사전 청크된 텍스트 + 메타데이터)이 있으면 그 텍스트를
그대로 사용해 색인한다. 단, 함께 있을 수 있는 `emb.npy` 같은 사전 계산 임베딩은 이 프로젝트가
사용하는 임베딩 모델(jhgan/ko-sroberta-multitask, 768차원)과 차원/공간이 다를 수 있어
사용하지 않고, 텍스트만 꺼내 우리 임베딩 파이프라인으로 다시 계산한다.

`chunks_meta.jsonl`에 여러 문서군(family)이 섞여 있는 경우(예: KR규칙 + SOLAS + 재결서 +
매뉴얼이 한 파일에 뒤섞인 경우), `--family-jsonl`로 실행하면 FAMILY_TO_DOMAIN 매핑에 따라
family별로 올바른 도메인 컬렉션에 나눠 담는다.

사용 예:
    python -m multi_agent_rag.ingest --domain case --path data/case
    python -m multi_agent_rag.ingest --family-jsonl data/regulation/chunks_meta.jsonl
    python -m multi_agent_rag.ingest --domain procedure --path data/procedure --exclude "SOLAS-2020-Consolidated-Edition.pdf"
"""
import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

from . import config
from .vectorstore import DomainVectorStore

# chunks_meta.jsonl의 family 값 -> 이 프로젝트의 도메인 매핑 (--family-jsonl 전용)
FAMILY_TO_DOMAIN = {
    "kr_rule": "regulation",
    "solas": "regulation",
    "verdict": "case",
    "manual": "procedure",
}

_PAGE_NUMBER_LINE = re.compile(r"^-?\s*\d+\s*-?$")
_CASE_ID_PATTERN = re.compile(r"[가-힣]{2,4}해심\s*제\s*\d{4}-\d+\s*호")
_BOILERPLATE_MIN_RATIO = 0.03  # 전체 페이지의 이 비율 이상에서 반복되는 줄은 보일러플레이트로 간주
_DOT_LEADER_RATIO_THRESHOLD = 0.05  # 목차(TOC)에 흔한 점선 리더 비율 임계값


def _extract_pages(path: Path) -> list[str]:
    reader = PdfReader(str(path))
    return [page.extract_text() or "" for page in reader.pages]


def _remove_boilerplate(pages: list[str]) -> str:
    """페이지 헤더/푸터처럼 여러 페이지에 반복 등장하는 줄과 페이지 번호를 제거한다."""
    page_lines = [[line.strip() for line in page.split("\n") if line.strip()] for page in pages]

    line_counts = Counter()
    for lines in page_lines:
        for line in set(lines):
            line_counts[line] += 1

    threshold = max(3, int(len(pages) * _BOILERPLATE_MIN_RATIO))
    boilerplate = {line for line, count in line_counts.items() if count >= threshold}

    cleaned_pages = []
    for lines in page_lines:
        kept = [
            line
            for line in lines
            if line not in boilerplate and not _PAGE_NUMBER_LINE.match(line)
        ]
        cleaned_pages.append(" ".join(kept))
    return "\n".join(cleaned_pages)


def _dot_leader_ratio(text: str) -> float:
    if not text:
        return 0.0
    return text.count("·") / len(text)


def _split_case_sections(text: str) -> list[tuple[str, str]]:
    """'OO해심 제YYYY-NNN호' 패턴을 기준으로 사건 단위 섹션을 나눈다.

    반환값: (case_id, section_text) 목록. case_id가 없는 선두 구간(표지/서문 등)은
    점선 리더 비율이 낮을 때만(=목차가 아닐 때만) 포함한다.
    """
    matches = list(_CASE_ID_PATTERN.finditer(text))
    if not matches:
        return [("", text)] if text.strip() else []

    sections = []
    front = text[: matches[0].start()].strip()
    if front and _dot_leader_ratio(front) < _DOT_LEADER_RATIO_THRESHOLD:
        sections.append(("", front))

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        segment = text[start:end]
        if _dot_leader_ratio(segment) >= _DOT_LEADER_RATIO_THRESHOLD:
            continue  # 목차(TOC) 항목으로 판단해 제외
        sections.append((match.group(0), segment))
    return sections


def _chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def _load_sections(file_path: Path) -> list[tuple[str, str]]:
    if file_path.suffix.lower() == ".pdf":
        pages = _extract_pages(file_path)
        cleaned_text = _remove_boilerplate(pages)
        return _split_case_sections(cleaned_text)
    return [("", file_path.read_text(encoding="utf-8", errors="ignore"))]


def _location_label(record: dict) -> str:
    section_path = (record.get("section_path") or "").strip()
    page_start, page_end = record.get("page_start"), record.get("page_end")
    page_label = f"p.{page_start}-{page_end}" if page_start is not None else ""
    return " / ".join(part for part in (section_path, page_label) if part)


def _record_to_doc(domain: str, jsonl_path: Path, record: dict, seq: int) -> tuple[str, dict, str] | None:
    text = (record.get("text") or "").strip()
    if not text:
        return None
    meta = {
        "source": record.get("doc_title") or record.get("doc_id") or jsonl_path.name,
        "location": _location_label(record),
    }
    doc_id = f"{domain}::{jsonl_path.stem}::{record.get('chunk_id', seq)}"
    return text, meta, doc_id


def _ingest_jsonl(domain: str, jsonl_path: Path, store: DomainVectorStore) -> int:
    """이미 청크된 jsonl(예: chunks_meta.jsonl)의 텍스트를 그대로 색인한다 (재청킹 없음)."""
    texts, metas, ids = [], [], []
    with jsonl_path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            doc = _record_to_doc(domain, jsonl_path, json.loads(line), i)
            if doc is None:
                continue
            text, meta, doc_id = doc
            texts.append(text)
            metas.append(meta)
            ids.append(doc_id)

    if not texts:
        return 0

    store.add_documents(texts, metas, ids)
    print(f"[ingest] {jsonl_path.name}: {len(texts)} chunks (사전 청크, 재사용)")
    return len(texts)


def ingest_family_jsonl(jsonl_path: str) -> dict:
    """family 필드를 기준으로 jsonl 레코드를 올바른 도메인 컬렉션에 나눠 담는다.

    반환값: {도메인: 색인된 청크 수}. FAMILY_TO_DOMAIN에 없는 family는 건너뛴다.
    """
    path = Path(jsonl_path)
    buckets: dict[str, list[tuple[str, dict, str]]] = {domain: [] for domain in config.DOMAINS}
    skipped_families = Counter()

    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            domain = FAMILY_TO_DOMAIN.get(record.get("family"))
            if domain is None:
                skipped_families[record.get("family")] += 1
                continue
            doc = _record_to_doc(domain, path, record, i)
            if doc is None:
                continue
            buckets[domain].append(doc)

    counts = {}
    for domain, docs in buckets.items():
        if not docs:
            continue
        texts, metas, ids = zip(*docs)
        DomainVectorStore(domain).add_documents(list(texts), list(metas), list(ids))
        counts[domain] = len(docs)
        print(f"[ingest] {path.name} -> '{domain}': {len(docs)} chunks")

    for family, count in skipped_families.items():
        print(f"[ingest] 건너뜀 (매핑되지 않은 family={family!r}): {count}개")

    return counts


def ingest_directory(domain: str, directory: str, exclude: set[str] | None = None) -> int:
    """directory 아래의 사전 청크 jsonl / .pdf / .txt 파일을 도메인 컬렉션에 색인한다.

    exclude에 파일명을 지정하면 해당 파일은 건너뛴다(다른 경로의 jsonl과 중복되는 문서를 제외할 때 사용).
    반환값: 색인된 청크 수.
    """
    store = DomainVectorStore(domain)
    source_dir = Path(directory)
    # macOS(APFS)는 한글 파일명을 NFD로 저장하므로, 사용자가 입력한 NFC 문자열과 바이트 단위로
    # 다를 수 있다. 정규화(NFC) 후 비교해야 --exclude가 한글 파일명에도 제대로 동작한다.
    exclude = {unicodedata.normalize("NFC", name) for name in (exclude or set())}

    total_chunks = 0
    for jsonl_path in source_dir.rglob("chunks_meta.jsonl"):
        if unicodedata.normalize("NFC", jsonl_path.name) in exclude:
            continue
        total_chunks += _ingest_jsonl(domain, jsonl_path, store)

    files = [
        p
        for p in source_dir.rglob("*")
        if p.suffix.lower() in (".pdf", ".txt") and unicodedata.normalize("NFC", p.name) not in exclude
    ]
    for file_path in files:
        chunk_texts: list[str] = []
        chunk_metas: list[dict] = []

        for case_id, section_text in _load_sections(file_path):
            for chunk in _chunk_text(section_text):
                chunk_texts.append(chunk)
                chunk_metas.append({"source": file_path.name, "case_id": case_id})

        if not chunk_texts:
            continue

        ids = [f"{domain}::{file_path.name}::{i}" for i in range(len(chunk_texts))]
        store.add_documents(chunk_texts, chunk_metas, ids)
        total_chunks += len(chunk_texts)
        print(f"[ingest] {file_path.name}: {len(chunk_texts)} chunks")

    return total_chunks


def main():
    parser = argparse.ArgumentParser(description="도메인 데이터 색인")
    parser.add_argument("--domain", choices=list(config.DOMAINS.keys()), help="--path와 함께 사용")
    parser.add_argument("--path", help="PDF/TXT/jsonl 파일이 있는 디렉토리 (--domain과 함께 사용)")
    parser.add_argument("--family-jsonl", help="family 필드로 여러 도메인에 나눠 담을 jsonl 파일 경로")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="색인에서 제외할 파일명 (다른 소스와 중복되는 문서를 뺄 때, 여러 번 지정 가능)",
    )
    args = parser.parse_args()

    if args.family_jsonl:
        counts = ingest_family_jsonl(args.family_jsonl)
        total = sum(counts.values())
        print(f"[ingest] 완료: 총 {total}개 청크를 도메인별로 나눠 색인했습니다: {counts}")
        return

    if not args.domain or not args.path:
        parser.error("--family-jsonl을 쓰지 않는 경우 --domain과 --path가 모두 필요합니다.")

    total = ingest_directory(args.domain, args.path, exclude=set(args.exclude))
    print(f"[ingest] 완료: 총 {total}개 청크를 '{args.domain}' 컬렉션에 색인했습니다.")


if __name__ == "__main__":
    main()
