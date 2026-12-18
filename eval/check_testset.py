"""Check eval/testset.csv before running the evaluation (no models needed, runs in seconds).

    python -m eval.check_testset

For every question it checks:
- id is unique, type is factual / multihop / unanswerable
- question_en is filled and question_gu is really written in Gujarati script
- answerable questions: every doc in gold_doc_id exists in the index, and every gold_snippet
  alternative appears word for word inside ONE indexed chunk of a gold document
  (this is exactly how eval/run_eval.py looks for it)
- unanswerable questions: gold_answer is NOT_FOUND and there is no gold document

gold_doc_id and gold_snippet may list alternatives separated by "|"
(e.g. "pmkisan_en|pmkisan_gu" and "<English phrase>|<Gujarati phrase>").
"""
import sys

import pandas as pd
import yaml

from src.ingest import gujarati_ratio

TYPES = {"factual", "multihop", "unanswerable"}


def split_alts(value) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [v.strip() for v in str(value).split("|") if v.strip()]


def check(tests: pd.DataFrame, chunks: pd.DataFrame) -> list[str]:
    problems = []
    known_docs = set(chunks["doc_id"])
    if tests["id"].duplicated().any():
        problems.append(f"duplicate ids: {sorted(tests.loc[tests['id'].duplicated(), 'id'])}")

    for t in tests.itertuples():
        where = f"{t.id}:"
        if t.type not in TYPES:
            problems.append(f"{where} unknown type {t.type!r}")
        if not isinstance(t.question_en, str) or not t.question_en.strip():
            problems.append(f"{where} question_en is empty")
        if not isinstance(t.question_gu, str) or gujarati_ratio(t.question_gu) < 0.5:
            problems.append(f"{where} question_gu is not mostly Gujarati script")

        docs, snips = split_alts(t.gold_doc_id), split_alts(t.gold_snippet)
        if t.type == "unanswerable":
            if str(t.gold_answer).strip() != "NOT_FOUND":
                problems.append(f"{where} unanswerable but gold_answer is not NOT_FOUND")
            if docs or snips:
                problems.append(f"{where} unanswerable but has a gold doc/snippet")
            continue

        if not docs:
            problems.append(f"{where} no gold_doc_id")
        for d in docs:
            if d not in known_docs:
                problems.append(f"{where} gold doc {d!r} is not in the index")
        if not snips:
            problems.append(f"{where} no gold_snippet")
        gold_text = chunks.loc[chunks["doc_id"].isin(docs), "text"].str.lower()
        for s in snips:
            if not gold_text.str.contains(s.lower(), regex=False).any():
                problems.append(f"{where} snippet not found inside one chunk of {docs}: {s!r}")
    return problems


def main():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    tests = pd.read_csv(cfg["eval"]["testset"])
    chunks = pd.read_parquet(cfg["data"]["chunks_path"])
    problems = check(tests, chunks)
    print(f"{len(tests)} questions: " + ", ".join(f"{k} {v}" for k, v in tests["type"].value_counts().items()))
    for p in problems:
        print("PROBLEM", p)
    if problems:
        sys.exit(f"{len(problems)} problem(s) found.")
    print("Test set OK: all gold snippets found in the index.")


if __name__ == "__main__":
    main()
