"""Evaluate every retrieval variant x language on your test set.

    python -m eval.run_eval                 # full run
    python -m eval.run_eval --limit 5       # quick test
    python -m eval.run_eval --retrieval-only   # skip LLM answers (fast)

RESUMABLE: each row is appended to results/answers.csv as soon as it is ready.
If you stop the run (Ctrl+C, laptop sleeps, Ollama crashes), just start it again:
rows already in answers.csv (same id + lang + variant) are skipped.
To start completely fresh, delete results/answers.csv.
(A full run re-does rows that an earlier --retrieval-only run left without an answer.)

Outputs:
  results/answers.csv           one row per question x language x variant
  results/retrieval_summary.csv hit@k and MRR
  results/answer_summary.csv    correctness and faithfulness
  results/judge_check.csv       20 rows for YOU to label (validates the LLM judge)
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.generate import answer, judge

R = Path("results")

# Fixed column order, so every appended row lines up with the CSV header.
COLUMNS = ["id", "type", "lang", "variant", "question", "gold_answer", "retrieved",
           "hit_doc", "mrr_doc", "hit_snippet", "answer", "correct", "faithful"]
KEY = ["id", "lang", "variant"]


def alternatives(value) -> list[str]:
    """'pmkisan_en|pmkisan_gu' -> ['pmkisan_en', 'pmkisan_gu']. Empty/NaN -> []."""
    if value is None or pd.isna(value):
        return []
    return [v.strip() for v in str(value).split("|") if v.strip()]


def retrieval_metrics(hits: pd.DataFrame, gold_doc: str, gold_snippet: str) -> dict:
    """Doc-level hit (right document in top-k) and snippet-level hit (exact passage found).
    gold_doc and gold_snippet may list alternatives separated by "|", e.g. the English AND the
    Gujarati version of the same scheme, so a Gujarati question that finds the Gujarati
    document is not counted as a miss."""
    gold_docs = set(alternatives(gold_doc))
    snips = [s.lower() for s in alternatives(gold_snippet)]
    doc_ranks = [r for r, d in zip(hits["rank"], hits["doc_id"]) if d in gold_docs]
    snip_ranks = [r for r, t in zip(hits["rank"], hits["text"]) if any(s in t.lower() for s in snips)]
    snip = bool(snips)
    return {"hit_doc": bool(doc_ranks), "mrr_doc": 1 / doc_ranks[0] if doc_ranks else 0.0,
            "hit_snippet": bool(snip_ranks) if snip else None}


def load_answers(out_path: Path) -> pd.DataFrame:
    """Read answers.csv. If a row appears twice (re-run), keep the newest one."""
    if not Path(out_path).exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(out_path, dtype={"id": str})
    return df.drop_duplicates(subset=KEY, keep="last").reset_index(drop=True)


def done_keys(out_path: Path, retrieval_only: bool) -> set:
    """(id, lang, variant) rows that are already finished in answers.csv."""
    df = load_answers(out_path)
    if not retrieval_only:  # a full run still needs answers for retrieval-only rows
        df = df[df["answer"].notna()]
    return set(zip(df["id"].astype(str), df["lang"], df["variant"]))


def append_row(row: dict, out_path: Path):
    """Add one row to the CSV right away, so nothing is lost if the run stops."""
    write_header = not Path(out_path).exists()
    pd.DataFrame([row], columns=COLUMNS).to_csv(out_path, mode="a", header=write_header,
                                                index=False)


def evaluate_one(t, lang: str, q: str, variant: str, retriever, llm, judge_llm, top_k: int,
                 retrieval_only: bool) -> dict:
    """Retrieve (and answer + judge) one question in one language with one variant."""
    hits = retriever.search(q, variant, top_k)
    row = {"id": str(t.id), "type": t.type, "lang": lang, "variant": variant,
           "question": q, "gold_answer": t.gold_answer, "retrieved": " | ".join(hits["chunk_id"])}
    if t.type != "unanswerable":
        row.update(retrieval_metrics(hits, t.gold_doc_id, t.gold_snippet))
    if not retrieval_only:
        ans = answer(q, hits, llm)
        row["answer"] = ans
        if t.type == "unanswerable":
            row["correct"] = "yes" if "NOT_FOUND" in ans else "no"
            row["faithful"] = row["correct"]
        else:
            grade = judge(q, t.gold_answer, ans, hits, judge_llm)
            row["correct"], row["faithful"] = grade.get("correct"), grade.get("faithful")
    return row


def evaluate(tests: pd.DataFrame, retriever, llm, judge_llm, variants: list[str], top_k: int,
             out_path: Path, retrieval_only: bool = False) -> pd.DataFrame:
    """Core loop. Appends new rows to out_path, skips rows already there, returns all rows.

    retriever / llm / judge_llm are passed in, so tests can use fake ones.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out_path, retrieval_only)
    print(f"{len(done)} rows already in {out_path}, skipping them.")
    for t in tests.itertuples():
        for lang, q in (("en", t.question_en), ("gu", t.question_gu)):
            for variant in variants:
                if (str(t.id), lang, variant) in done:
                    continue
                row = evaluate_one(t, lang, q, variant, retriever, llm, judge_llm, top_k,
                                   retrieval_only)
                append_row(row, out_path)
                print(t.id, lang, variant, row.get("hit_doc"), row.get("correct"))
    df = load_answers(out_path)
    df.to_csv(out_path, index=False)  # rewrite without duplicate rows
    return df


def as_number(series: pd.Series) -> pd.Series:
    """True/False (or 'True'/'False' read back from CSV) -> 1.0/0.0, anything else -> NaN."""
    return series.astype(str).str.lower().map({"true": 1.0, "false": 0.0})


def summarize(df: pd.DataFrame, results_dir: Path, retrieval_only: bool = False,
              answer_variants: list[str] | None = None):
    """Write the summary CSVs from ALL rows in answers.csv (not just this run's)."""
    results_dir = Path(results_dir)
    ans_q = df[df["type"] != "unanswerable"].assign(hit_doc=lambda d: as_number(d["hit_doc"]),
                                                    mrr_doc=lambda d: d["mrr_doc"].astype(float),
                                                    hit_snippet=lambda d: as_number(d["hit_snippet"]))
    # hit_at_k / mrr: was the right DOCUMENT retrieved? hit_snippet: was the chunk holding the
    # gold sentence retrieved? (stricter: the right document can be found via the wrong chunk)
    ret = ans_q.groupby(["variant", "lang"]).agg(hit_at_k=("hit_doc", "mean"),
                                                 mrr=("mrr_doc", "mean"),
                                                 hit_snippet=("hit_snippet", "mean"),
                                                 n=("id", "count")).round(3)
    ret.to_csv(results_dir / "retrieval_summary.csv")
    print("\nRetrieval:\n", ret)

    answered = df.dropna(subset=["answer"])
    # Only score the variants this run answers: rows left over from an older, larger variant
    # list cover just a few questions and would make an unfair, half-finished average.
    if answer_variants:
        answered = answered[answered["variant"].isin(answer_variants)]
    if retrieval_only or answered.empty:
        return
    scored = answered.assign(
        correct_score=answered["correct"].map({"yes": 1.0, "partial": 0.5, "no": 0.0}),
        faithful_score=answered["faithful"].map({"yes": 1.0, "no": 0.0}))
    ans_sum = scored.groupby(["variant", "lang"]).agg(correct_score=("correct_score", "mean"),
                                                      faithful_score=("faithful_score", "mean"),
                                                      n=("id", "count")).round(3)
    ans_sum.to_csv(results_dir / "answer_summary.csv")
    print("\nAnswers:\n", ans_sum)

    # Sample for human labelling: fill the human_correct column (yes / partial / no).
    # Never overwrite it: you may already have typed your labels into it.
    jc = results_dir / "judge_check.csv"
    if jc.exists():
        print(f"\n{jc} already exists, not overwriting your labels.")
        return
    sample = answered.sample(min(20, len(answered)), random_state=0)
    sample[["id", "lang", "variant", "question", "gold_answer", "answer", "correct"]] \
        .assign(human_correct="").to_csv(jc, index=False)


def main():
    from src.generate import llm_fn, make_translator
    from src.index import load_embedder
    from src.retrieve import Retriever, load_reranker

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retrieval-only", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml"))
    R.mkdir(exist_ok=True)
    tests = pd.read_csv(cfg["eval"]["testset"], dtype={"id": str}).head(args.limit)
    chunks = pd.read_parquet(cfg["data"]["chunks_path"])
    variants = cfg["eval"]["variants"]

    threads = cfg.get("num_threads")
    llm = llm_fn(cfg["models"]["llm"], num_threads=threads)
    judge_llm = llm_fn(cfg["models"]["judge_llm"], num_threads=threads)
    retriever = Retriever(chunks, Path(cfg["data"]["index_dir"]),
                          embed=load_embedder(cfg["models"]["embedder"]),
                          translate=make_translator(llm),
                          rerank=load_reranker(cfg["models"]["reranker"])
                          if "R4_rerank" in variants else None,
                          candidates=cfg["retrieval"]["candidates"])

    df = evaluate(tests, retriever, llm, judge_llm, variants, cfg["retrieval"]["top_k"],
                  R / "answers.csv", args.retrieval_only)
    summarize(df, R, args.retrieval_only, answer_variants=variants)


if __name__ == "__main__":
    main()
