"""Aggregate results/*.jsonl into tables for the report.

    uv run --with pandas scripts/evaluate.py

Writes to results/: main_table.csv, per_skill.csv, error_categories.csv, errors_sample.md
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import ROOT, load_train, typical_error_values  # noqa: E402

RES = ROOT / "results"
ORDER = ["zero_cot", "few_cot", "pot"]
N_SAMPLE = 15


def load_results() -> pd.DataFrame:
    rows = []
    for p in sorted(RES.glob("*.jsonl")):
        if p.stem.endswith("_debug"):
            continue
        rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["strategy"] = pd.Categorical(df["strategy"], ORDER, ordered=True)
    return df


def categorize(df: pd.DataFrame) -> pd.DataFrame:
    train = {r["id"]: r for r in load_train()}
    typ = {i: typical_error_values(r) for i, r in train.items()}

    def cat(r):
        if r["correct"]:
            return "correct"
        if r["pred"] is None:
            return "no_answer"
        if r["pred"] in typ[r["id"]]:
            return "typical_error"
        return "other"

    df["category"] = df.apply(cat, axis=1)
    df["statement"] = df["id"].map(lambda i: train[i]["statement"])
    return df


def main():
    df = categorize(load_results())
    pd.set_option("display.width", 160)

    main_t = (df.groupby(["model", "strategy"], observed=True)
                .agg(n=("correct", "size"), accuracy=("correct", "mean"),
                     mean_tokens=("n_tokens", "mean"), time_s=("strategy_time_s", "first"))
                .round({"accuracy": 4, "mean_tokens": 1, "time_s": 1}).reset_index())
    main_t.to_csv(RES / "main_table.csv", index=False)
    print("=== Main table ===\n", main_t.to_string(index=False), "\n")

    per_skill = df.pivot_table(index="skill", columns=["model", "strategy"], values="correct",
                               aggfunc="mean", observed=True).round(3)
    per_skill.columns = [f"{m}_{s}" for m, s in per_skill.columns]
    per_skill.insert(0, "n", df.groupby("skill")["id"].nunique())
    per_skill.to_csv(RES / "per_skill.csv")

    best_col = main_t.sort_values("accuracy").iloc[-1]
    best = f"{best_col['model']}_{best_col['strategy']}"
    print(f"=== 5 worst skills for best config ({best}) ===")
    print(per_skill.sort_values(best)[["n", best]].head(5).to_string(), "\n")

    for m in df["model"].unique():
        a, b = f"{m}_pot", f"{m}_zero_cot"
        if a in per_skill and b in per_skill:
            gain = (per_skill[a] - per_skill[b]).sort_values(ascending=False)
            print(f"=== {m}: largest PoT − zero-shot CoT gains ===")
            print(gain.head(5).round(3).to_string(), "\n")

    errs = (df[~df["correct"]].groupby(["model", "strategy", "category"], observed=True).size()
            .unstack(fill_value=0).reset_index())
    errs.to_csv(RES / "error_categories.csv", index=False)
    print("=== Error categories ===\n", errs.to_string(index=False), "\n")

    other = df[(df["category"] == "other")
               & (df["model"] == best_col["model"]) & (df["strategy"] == best_col["strategy"])]
    sample = other.sample(min(N_SAMPLE, len(other)), random_state=42)
    lines = [f"# {N_SAMPLE} 'other' errors — {best}\n"]
    for _, r in sample.iterrows():
        lines += [f"## {r['id']} ({r['skill']}) gold={r['gold']} pred={r['pred']}",
                  f"**Задача:** {r['statement']}\n", "```", r["output"].strip(), "```\n"]
    (RES / "errors_sample.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote tables and {len(sample)} error samples to {RES}")


if __name__ == "__main__":
    main()
