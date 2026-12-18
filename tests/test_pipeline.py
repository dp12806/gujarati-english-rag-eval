"""Plumbing test with NO model downloads and NO network: fake embedder, fake translator,
fake reranker, fake LLM and fake judge. The documents and questions below are made up
for testing only.
Run:  python -m tests.test_pipeline
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from eval.error_analysis import (count_categories, plot_counts, read_error_sheet,
                                 select_failures, write_error_sheet)
from eval.run_eval import evaluate, load_answers, summarize
from src.download import (choose_extension, existing_file, extension_from_content_type,
                          extension_from_url, is_valid_doc_id, read_sources)
from src.index import build_indexes, tokenize
from src.ingest import build_chunks, gujarati_ratio
from src.retrieve import Retriever, rrf

VARIANTS = ["R1_vector", "R2_hybrid", "R3_translate", "R4_rerank"]


def fake_embed(texts):
    """Bag-of-words hashing embedder, only for testing."""
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in tokenize(t):
            out[i, hash(w) % 256] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


def fake_rerank(q, texts):
    return [len(set(tokenize(q)) & set(tokenize(t))) for t in texts]


class FakeLLM:
    """Answers NOT_FOUND for the English 'spaceship' question and a cited answer otherwise
    (so the Gujarati unanswerable question is NOT refused -> a failure to find later)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        question = prompt.split("Question:")[-1]
        if "spaceship" in question:
            return "NOT_FOUND"
        return "Seeds and fertiliser are given [farm_en::000]"


def fake_judge(prompt: str) -> str:
    """Fixed JSON: 'yes' for English questions, 'partial' for Gujarati ones."""
    question = prompt.split("Question:")[1].split("Gold answer:")[0]
    verdict = "partial" if gujarati_ratio(question) > 0.3 else "yes"
    return f'Sure! {{"correct": "{verdict}", "faithful": "yes"}}'


def make_corpus(d: Path):
    raw, idx = d / "raw", d / "index"
    raw.mkdir()
    (raw / "scholarship_en.txt").write_text(
        "The scholarship scheme supports students. Family income must be below the limit. " * 30)
    (raw / "scholarship_gu.txt").write_text("આ શિષ્યવૃત્તિ યોજના વિદ્યાર્થીઓ માટે છે. " * 60,
                                            encoding="utf-8")
    (raw / "farm_en.txt").write_text("The farm scheme gives seeds and fertiliser to farmers. " * 30)
    chunks = build_chunks(raw, size=50, overlap=10)
    build_indexes(chunks, fake_embed, idx)
    return chunks, idx


def make_tests() -> pd.DataFrame:
    return pd.DataFrame([
        {"id": "t1", "type": "factual", "question_en": "What does the farm scheme give farmers?",
         "question_gu": "શિષ્યવૃત્તિ યોજના કોના માટે છે?", "gold_answer": "seeds and fertiliser",
         "gold_doc_id": "farm_en", "gold_snippet": "gives seeds and fertiliser"},
        {"id": "t2", "type": "unanswerable", "question_en": "Who pays for the spaceship?",
         "question_gu": "અવકાશયાન માટે કોણ ચૂકવે છે?", "gold_answer": "NOT_FOUND",
         "gold_doc_id": None, "gold_snippet": None},
    ])


def test_retrieval(chunks, idx):
    assert set(chunks["lang"]) == {"en", "gu"}, chunks["lang"].unique()
    assert gujarati_ratio("યોજના") == 1.0
    r = Retriever(chunks, idx, fake_embed, translate=lambda q: q, rerank=fake_rerank)
    for v in VARIANTS:
        hits = r.search("farmers seeds scheme", v, k=3)
        print(v, hits["doc_id"].tolist())
        assert hits.iloc[0]["doc_id"] == "farm_en", v
    gu = r.search("શિષ્યવૃત્તિ યોજના", "R2_hybrid", k=3)
    assert gu.iloc[0]["doc_id"] == "scholarship_gu"
    assert rrf([[1, 2, 3], [3, 1]])[0] == 1
    return r


def test_evaluate(retriever, results: Path):
    out = results / "answers.csv"
    tests = make_tests()

    # 1) "interrupted" run: only the first question
    llm = FakeLLM()
    evaluate(tests.head(1), retriever, llm, fake_judge, VARIANTS, 3, out)
    assert len(load_answers(out)) == 1 * 2 * len(VARIANTS)

    # 2) resume with all questions: only the missing rows are computed
    llm2 = FakeLLM()
    df = evaluate(tests, retriever, llm2, fake_judge, VARIANTS, 3, out)
    assert len(df) == 2 * 2 * len(VARIANTS), len(df)
    # only the second question was answered: 2 languages x 4 variants
    assert llm2.calls == 2 * len(VARIANTS), llm2.calls

    # 3) run again: nothing new, no duplicate rows in the file
    llm3 = FakeLLM()
    evaluate(tests, retriever, llm3, fake_judge, VARIANTS, 3, out)
    raw = pd.read_csv(out)
    assert llm3.calls == 0 and len(raw) == 16
    assert not raw.duplicated(subset=["id", "lang", "variant"]).any()

    # row contents
    t1_en = raw[(raw["id"] == "t1") & (raw["lang"] == "en")]
    assert t1_en["hit_doc"].all() and t1_en["hit_snippet"].all()
    assert set(t1_en["correct"]) == {"yes"}
    assert set(raw[(raw["id"] == "t1") & (raw["lang"] == "gu")]["correct"]) == {"partial"}
    t2 = raw[raw["id"] == "t2"]
    assert set(t2[t2["lang"] == "en"]["correct"]) == {"yes"}   # refused correctly
    assert set(t2[t2["lang"] == "gu"]["correct"]) == {"no"}    # did not refuse
    assert t2["hit_doc"].isna().all()                           # no gold doc

    # summaries are built from the full CSV
    summarize(load_answers(out), results)
    ret = pd.read_csv(results / "retrieval_summary.csv")
    assert len(ret) == len(VARIANTS) * 2 and set(ret["n"]) == {1}
    assert ret[ret["lang"] == "en"]["hit_at_k"].eq(1.0).all()
    ans = pd.read_csv(results / "answer_summary.csv").set_index(["variant", "lang"])
    assert ans.loc[("R1_vector", "en"), "correct_score"] == 1.0          # (1 + 1) / 2
    assert ans.loc[("R1_vector", "gu"), "correct_score"] == 0.25         # (0.5 + 0) / 2
    jc = pd.read_csv(results / "judge_check.csv")
    assert len(jc) == 16 and "human_correct" in jc

    # retrieval-only rows are kept separate from answered ones: a full run fills them in
    out2 = results / "answers_ret_only.csv"
    evaluate(tests, retriever, FakeLLM(), fake_judge, VARIANTS, 3, out2, retrieval_only=True)
    assert load_answers(out2)["answer"].isna().all()
    df2 = evaluate(tests, retriever, FakeLLM(), fake_judge, VARIANTS, 3, out2)
    assert len(df2) == 16 and df2["answer"].notna().all()
    return out


def test_error_analysis(answers: Path, results: Path):
    sheet_path = results / "error_sheet.csv"
    failures = write_error_sheet(answers, sheet_path)
    # t1 gu (judge: partial; Gujarati question retrieves the Gujarati doc, not farm_en)
    # + t2 gu (did not refuse) = 2 rows x 4 variants
    assert len(failures) == 2 * len(VARIANTS), failures
    assert set(failures["lang"]) == {"gu"}
    assert open(sheet_path, encoding="utf-8-sig").readline().startswith("#")
    assert "should_have_refused" in open(sheet_path, encoding="utf-8-sig").read()

    sheet = read_error_sheet(sheet_path)
    assert len(sheet) == len(failures) and sheet["failure_category"].isna().all()

    # retrieval-only rows: hit_doc False is a failure even without answers
    ret_only = pd.DataFrame([{"id": "x", "type": "factual", "lang": "en", "variant": "R1_vector",
                              "hit_doc": False}])
    assert len(select_failures(ret_only)) == 1

    # pretend the student labelled some rows, then summarize
    sheet.loc[0, "failure_category"] = "retrieval_miss"
    sheet.loc[1, "failure_category"] = "Hallucination "
    counts = count_categories(sheet)
    assert counts.loc["retrieval_miss", "Gujarati"] == 1
    assert counts.loc["hallucination", "Gujarati"] == 1
    plot_counts(counts, results / "failure_categories.png")
    assert (results / "failure_categories.png").stat().st_size > 0


def test_download_helpers(tmp: Path):
    assert extension_from_url("https://site.example/docs/Guide.PDF?v=2") == ".pdf"
    assert extension_from_url("https://site.example/scheme.aspx?id=4") is None
    assert extension_from_content_type("text/html; charset=utf-8") == ".html"
    assert extension_from_content_type(None) is None
    assert choose_extension("https://site.example/page", "application/pdf") == ".pdf"
    assert choose_extension("https://site.example/a.htm", "application/pdf") == ".htm"
    assert choose_extension("https://site.example/file", "application/zip") == ".bin"
    assert is_valid_doc_id("scheme_a-en") and not is_valid_doc_id("../evil")
    assert not is_valid_doc_id("has space")

    raw = tmp / "dl_raw"
    raw.mkdir()
    assert existing_file(raw, "doc1") is None
    (raw / "doc1.pdf.part").write_bytes(b"x")  # unfinished download does not count
    assert existing_file(raw, "doc1") is None
    (raw / "doc1.pdf").write_bytes(b"x")
    assert existing_file(raw, "doc1") == raw / "doc1.pdf"

    # the real sources.csv: every row (example_ rows are skipped) has a safe doc_id and a URL
    for row in read_sources(Path("sources.csv")):
        assert is_valid_doc_id(row["doc_id"]) and row["url"].startswith("http"), row
    src = tmp / "sources.csv"
    src.write_text("doc_id,url,language,title,publisher,accessed_date,notes\n"
                   "example_x,https://example.org/a.pdf,en,,,,\n"
                   "my_doc,https://site.example/a.pdf,en,,,,\n"
                   ",,,,,,\n", encoding="utf-8")
    assert [r["doc_id"] for r in read_sources(src)] == ["my_doc"]


def main():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        chunks, idx = make_corpus(d)
        retriever = test_retrieval(chunks, idx)
        results = d / "results"
        answers = test_evaluate(retriever, results)
        test_error_analysis(answers, results)
        test_download_helpers(d)
    print("All plumbing checks passed.")


if __name__ == "__main__":
    main()
