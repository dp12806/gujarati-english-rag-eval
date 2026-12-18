"""Error analysis: collect the failures, label them by hand, then count them.

Step 1 - make the sheet:
    python -m eval.error_analysis
  -> results/error_sheet.csv with every failed row from results/answers.csv:
     - the right document was not retrieved (hit_doc is False), or
     - the judge said the answer is wrong or partial (correct is no / partial), or
     - an unanswerable question was answered instead of NOT_FOUND.

Step 2 - open error_sheet.csv (Excel / Google Sheets / LibreOffice) and fill the
failure_category column for at least 15 rows with ONE of the categories below.
Read the question, the retrieved chunk ids and the answer to decide.

Step 3 - count them and make a chart:
    python -m eval.error_analysis --summarize
  -> prints counts per language and saves results/failure_categories.png
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("results")

CATEGORIES = {
    "retrieval_miss": "the right document was not in the top-k at all",
    "wrong_chunk": "right document, but not the chunk that contains the answer",
    "translation_error": "the question translation (R3) or the Gujarati answer was wrong",
    "hallucination": "the answer states something that is not in the retrieved context",
    "should_have_refused": "the answer is not in the documents but the model answered anyway",
    "other": "anything else (write a note)",
}
SHEET_COLUMNS = ["id", "type", "lang", "variant", "question", "gold_answer", "retrieved",
                 "hit_doc", "answer", "correct", "faithful", "why_selected",
                 "failure_category", "notes"]


def is_false(series: pd.Series) -> pd.Series:
    """True where the value is False (also works for 'False' read back from a CSV)."""
    return series.astype(str).str.strip().str.lower() == "false"


def select_failures(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that went wrong, with a short reason why each was selected."""
    df = df.copy()
    for col in SHEET_COLUMNS:  # e.g. a --retrieval-only run has no answer column values
        if col not in df:
            df[col] = None
    correct = df["correct"].astype(str).str.strip().str.lower()
    unanswerable = df["type"] == "unanswerable"
    answered = df["answer"].notna()

    retrieval_failed = ~unanswerable & is_false(df["hit_doc"])
    answer_wrong = ~unanswerable & correct.isin(["no", "partial"])
    not_refused = unanswerable & answered & ~df["answer"].astype(str).str.contains("NOT_FOUND")

    reasons = []
    for r, a, n in zip(retrieval_failed, answer_wrong, not_refused):
        why = []
        if r:
            why.append("doc not retrieved")
        if a:
            why.append("judge: wrong/partial")
        if n:
            why.append("did not refuse")
        reasons.append("; ".join(why))
    df["why_selected"] = reasons

    failures = df[retrieval_failed | answer_wrong | not_refused].copy()
    failures["failure_category"] = ""
    failures["notes"] = ""
    return failures[SHEET_COLUMNS].sort_values(["lang", "id", "variant"]).reset_index(drop=True)


def header_lines() -> list[str]:
    lines = ["# Fill failure_category with ONE of these (leave rows you skip empty):"]
    lines += [f"#   {name}: {meaning}" for name, meaning in CATEGORIES.items()]
    return lines


def write_error_sheet(answers_path: Path, out_path: Path) -> pd.DataFrame:
    df = pd.read_csv(answers_path, dtype={"id": str})
    failures = select_failures(df)
    # utf-8-sig (with a BOM) so Excel shows Gujarati text correctly
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("\n".join(header_lines()) + "\n")
        failures.to_csv(f, index=False)
    return failures


def read_error_sheet(path: Path) -> pd.DataFrame:
    """Read the sheet, skipping the '# ...' comment lines at the top."""
    with open(path, encoding="utf-8-sig") as f:
        n_comment = 0
        for line in f:
            if not line.startswith("#"):
                break
            n_comment += 1
    return pd.read_csv(path, skiprows=n_comment, encoding="utf-8-sig",
                       dtype={"id": str, "failure_category": str, "notes": str})


def has_labels(sheet: pd.DataFrame) -> bool:
    return sheet["failure_category"].fillna("").astype(str).str.strip().ne("").any()


def count_categories(sheet: pd.DataFrame) -> pd.DataFrame:
    """Table: one row per category, one column per language, values = counts."""
    labelled = sheet.assign(failure_category=sheet["failure_category"].fillna("")
                            .astype(str).str.strip().str.lower())
    labelled = labelled[labelled["failure_category"] != ""]
    unknown = sorted(set(labelled["failure_category"]) - set(CATEGORIES))
    if unknown:
        print(f"WARNING: unknown categories {unknown} (allowed: {', '.join(CATEGORIES)})")
    counts = pd.crosstab(labelled["failure_category"], labelled["lang"])
    return counts.rename(columns={"en": "English", "gu": "Gujarati"})


def plot_counts(counts: pd.DataFrame, out_png: Path):
    ax = counts.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Number of failures")
    ax.set_xlabel("")
    ax.set_title("Failure categories: English vs. Gujarati (hand-labelled)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", action="store_true", help="count the categories you filled in")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-create error_sheet.csv even if you already labelled rows in it")
    args = ap.parse_args()
    sheet_path = R / "error_sheet.csv"

    if args.summarize:
        if not sheet_path.exists():
            print(f"{sheet_path} not found. Run `python -m eval.error_analysis` first.")
            return
        sheet = read_error_sheet(sheet_path)
        if not has_labels(sheet):
            print(f"No failure_category filled in {sheet_path} yet.")
            return
        counts = count_categories(sheet)
        print(counts)
        plot_counts(counts, R / "failure_categories.png")
        print(f"Saved {R / 'failure_categories.png'}")
        return

    if sheet_path.exists() and has_labels(read_error_sheet(sheet_path)) and not args.overwrite:
        print(f"{sheet_path} already has your labels; not overwriting. "
              "Use --overwrite to rebuild it (your labels will be lost).")
        return
    failures = write_error_sheet(R / "answers.csv", sheet_path)
    print(f"{len(failures)} failures -> {sheet_path}")
    print(failures.groupby(["lang", "variant"]).size().rename("failures"))


if __name__ == "__main__":
    main()
