"""Charts + judge agreement.

    python -m eval.summarize

Before running: open results/judge_check.csv and fill the human_correct column
(yes / partial / no) yourself. That measures how much you can trust the LLM judge.
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("results")


def bar(table: pd.DataFrame, col: str, ylabel: str, title: str, fname: str):
    piv = table.reset_index().pivot(index="variant", columns="lang", values=col)
    piv = piv.rename(columns={"en": "English", "gu": "Gujarati"})
    ax = piv.plot(kind="bar", figsize=(8, 5))
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(R / fname, dpi=150)
    plt.close()


def main():
    ret = pd.read_csv(R / "retrieval_summary.csv").set_index(["variant", "lang"])
    bar(ret, "hit_at_k", "Hit@5 (right document retrieved)", "Retrieval: English vs. Gujarati",
        "retrieval_en_vs_gu.png")

    if (R / "answer_summary.csv").exists():
        ans = pd.read_csv(R / "answer_summary.csv").set_index(["variant", "lang"])
        bar(ans, "correct_score", "Answer correctness", "Answers: English vs. Gujarati",
            "answers_en_vs_gu.png")

    jc = R / "judge_check.csv"
    if jc.exists():
        j = pd.read_csv(jc).dropna(subset=["human_correct"])
        j = j[j["human_correct"].astype(str).str.strip() != ""]
        if len(j):
            agree = (j["human_correct"].str.strip().str.lower() == j["correct"].str.lower()).mean()
            print(f"LLM judge agrees with your labels on {agree:.0%} of {len(j)} answers")
        else:
            print("Fill human_correct in results/judge_check.csv to measure judge agreement.")


if __name__ == "__main__":
    main()
