"""Read documents -> clean text -> overlapping chunks with metadata.

    python -m src.ingest

Each chunk: chunk_id | doc_id | lang | text | source_file
doc_id = file name without extension (use the same name in testset.csv gold_doc_id).
"""
import re
import unicodedata
from pathlib import Path

import pandas as pd
import yaml


def gujarati_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("઀" <= c <= "૿" for c in letters) / len(letters)


def extract_text(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".pdf":
        import fitz  # pymupdf
        with fitz.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    if suf in {".html", ".htm"}:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text("\n")
    return path.read_text(encoding="utf-8", errors="ignore")


def clean(text: str) -> str:
    # NFKC turns typographic ligatures like "\ufb01" (one character) back into "fi", so a search
    # for "refills" matches the PDF-style spelling. Gujarati text is unchanged by it (checked).
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)]


def build_chunks(raw_dir: Path, size: int, overlap: int) -> pd.DataFrame:
    rows = []
    for path in sorted(raw_dir.glob("*")):
        if path.suffix.lower() not in {".pdf", ".html", ".htm", ".txt"}:
            continue
        text = clean(extract_text(path))
        lang = "gu" if gujarati_ratio(text) > 0.3 else "en"
        for i, ch in enumerate(chunk_words(text, size, overlap)):
            rows.append({"chunk_id": f"{path.stem}::{i:03d}", "doc_id": path.stem, "lang": lang,
                         "text": ch, "source_file": path.name})
    return pd.DataFrame(rows)


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    df = build_chunks(Path(cfg["data"]["raw_dir"]), cfg["chunking"]["words_per_chunk"],
                      cfg["chunking"]["overlap_words"])
    out = Path(cfg["data"]["chunks_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"{len(df)} chunks from {df['doc_id'].nunique()} documents")
    print(df.groupby("lang")["doc_id"].nunique().rename("documents"))


if __name__ == "__main__":
    main()
