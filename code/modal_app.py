"""Stage 4: prompting experiments on Modal (vLLM, bfloat16).

    modal run modal_app.py                       # teacher few-shot + eval of both models, all strategies
    modal run modal_app.py --limit 20            # debug on 20 validation rows
    modal run modal_app.py --stage teacher       # only regenerate data/fewshot.json
    modal run modal_app.py --stage eval --strategies pot --models gemma

Outputs: data/fewshot.json, results/{model}_{strategy}.jsonl
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import modal

from src.common import (
    ROOT, extract_answer, extract_code, load_train, load_val_ids, normalize,
    prompt_few_cot, prompt_pot, prompt_zero_cot, run_pot,
)

VLLM_VERSION = "0.33.0"
MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
TEACHER = "Qwen/Qwen3.5-9B"          # fallback: "Qwen/Qwen3-8B"
STRATEGIES = ["zero_cot", "few_cot", "pot"]
MAX_TOKENS = 1024
FEWSHOT_PER_SKILL = 3
TEACHER_CANDIDATES_PER_SKILL = 6
SEED = 42

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface-hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/root/.cache/huggingface"})
    .add_local_python_source("src")
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache}
SECRETS = [modal.Secret.from_name("huggingface-secret")]

app = modal.App("hw4-prompting", image=image)


def _load_llm(model_id: str, gpu_mem: float = 0.90):
    import vllm

    return vllm.LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=gpu_mem,
        limit_mm_per_prompt={"image": 0},
        seed=SEED,
    )


def _greedy():
    import vllm

    return vllm.SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)


# ---------------------------------------------------------------- teacher (train-part only)

@app.function(gpu="L40S", volumes=VOLUMES, secrets=SECRETS, timeout=60 * 60)
def teacher_solve(problems: list[dict], model_id: str = TEACHER) -> list[dict]:
    """problems: [{id, statement}] from train-part. Returns teacher CoT solutions."""
    llm = _load_llm(model_id, gpu_mem=0.92)
    convs = [prompt_zero_cot(p["statement"]) for p in problems]
    outs = llm.chat(convs, _greedy(), chat_template_kwargs={"enable_thinking": False})
    return [{"id": p["id"], "solution": o.outputs[0].text.strip()} for p, o in zip(problems, outs)]


# ---------------------------------------------------------------- student evaluation

@app.function(gpu="L4", volumes=VOLUMES, secrets=SECRETS, timeout=60 * 60)
def eval_model(model_id: str, jobs: dict[str, list[dict]]) -> dict[str, dict]:
    """jobs: {strategy: [{id, messages}]}. Returns per strategy: rows with raw output/pred + wall time."""
    llm = _load_llm(model_id)
    params = _greedy()
    results = {}
    for strategy, items in jobs.items():
        t0 = time.time()
        outs = llm.chat([it["messages"] for it in items], params)
        gen_time = time.time() - t0
        rows = []
        for it, o in zip(items, outs):
            text = o.outputs[0].text
            row = {"id": it["id"], "output": text, "n_tokens": len(o.outputs[0].token_ids)}
            if strategy == "pot":
                code = extract_code(text)
                exec_out = run_pot(code) if code else None
                row["code_ran"] = exec_out is not None
                row["raw_pred"] = exec_out if exec_out is not None else extract_answer(text)
            else:
                row["raw_pred"] = extract_answer(text)
            rows.append(row)
        results[strategy] = {"time_s": gen_time, "rows": rows}
        print(f"[{model_id}] {strategy}: {len(items)} prompts in {gen_time:.1f}s")
    return results


# ---------------------------------------------------------------- local orchestration

def run_teacher(train_part: list[dict], limit_skills: int = 0) -> None:
    import random

    rng = random.Random(SEED)
    by_skill = defaultdict(list)
    for r in train_part:
        by_skill[r["skill"]].append(r)
    candidates = []
    for skill in sorted(by_skill)[: limit_skills or None]:
        rows = sorted(by_skill[skill], key=lambda r: r["id"])
        candidates += rng.sample(rows, min(TEACHER_CANDIDATES_PER_SKILL, len(rows)))

    print(f"Teacher {TEACHER}: solving {len(candidates)} train-part problems")
    sols = {s["id"]: s["solution"] for s in teacher_solve.remote(
        [{"id": r["id"], "statement": r["statement"]} for r in candidates])}

    fewshot = defaultdict(list)
    n_ok = 0
    for r in candidates:
        sol = sols[r["id"]]
        if normalize(extract_answer(sol)) == r["answer"]:   # keep only verified solutions
            n_ok += 1
            if len(fewshot[r["skill"]]) < FEWSHOT_PER_SKILL:
                fewshot[r["skill"]].append({"id": r["id"], "statement": r["statement"], "solution": sol})
    print(f"Teacher correct: {n_ok}/{len(candidates)}; skills with <3 examples: "
          f"{[s for s in by_skill if len(fewshot[s]) < FEWSHOT_PER_SKILL]}")
    (ROOT / "data" / "fewshot.json").write_text(json.dumps(fewshot, ensure_ascii=False, indent=1), encoding="utf-8")


def build_jobs(val: list[dict], strategies: list[str]) -> dict[str, list[dict]]:
    fewshot = {}
    if "few_cot" in strategies:
        fewshot = json.loads((ROOT / "data" / "fewshot.json").read_text(encoding="utf-8"))
    jobs = {}
    for s in strategies:
        items = []
        for r in val:
            if s == "zero_cot":
                msgs = prompt_zero_cot(r["statement"])
            elif s == "few_cot":
                msgs = prompt_few_cot(r["statement"], fewshot.get(r["skill"], []))
            elif s == "pot":
                msgs = prompt_pot(r["statement"])
            else:
                raise ValueError(s)
            items.append({"id": r["id"], "messages": msgs})
        jobs[s] = items
    return jobs


@app.local_entrypoint()
def main(stage: str = "all", limit: int = 0, models: str = "gemma,mamay", strategies: str = ",".join(STRATEGIES)):
    train = load_train()
    val_ids = load_val_ids()
    train_part = [r for r in train if r["id"] not in val_ids]
    val = [r for r in train if r["id"] in val_ids]
    if limit:
        val = val[:limit]
    strat_list = [s for s in strategies.split(",") if s]

    if stage in ("teacher", "all"):
        if stage == "teacher" or not (ROOT / "data" / "fewshot.json").exists():
            run_teacher(train_part)
    if stage not in ("eval", "all"):
        return

    jobs = build_jobs(val, strat_list)
    by_id = {r["id"]: r for r in val}
    model_keys = [m for m in models.split(",") if m]
    calls = {m: eval_model.spawn(MODELS[m], jobs) for m in model_keys}

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    for m, call in calls.items():
        res = call.get()
        for s, payload in res.items():
            path = out_dir / f"{m}_{s}{'_debug' if limit else ''}.jsonl"
            correct = 0
            with open(path, "w", encoding="utf-8") as f:
                for row in payload["rows"]:
                    gold = by_id[row["id"]]
                    pred = normalize(row["raw_pred"])
                    ok = pred == gold["answer"]
                    correct += ok
                    f.write(json.dumps({
                        **row, "model": m, "strategy": s, "skill": gold["skill"],
                        "pred": pred, "gold": gold["answer"], "correct": ok,
                        "strategy_time_s": payload["time_s"],
                    }, ensure_ascii=False) + "\n")
            n = len(payload["rows"])
            print(f"{m:6s} {s:9s} acc={correct / n:.3f} ({correct}/{n})  time={payload['time_s']:.0f}s -> {path.name}")
