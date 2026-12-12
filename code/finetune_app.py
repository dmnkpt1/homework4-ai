"""Stage 5: LoRA SFT of Gemma-3-4B-it on verified teacher CoT solutions, eval on val, inference on test.

    modal run finetune_app.py --stage teacher     # Qwen3.5-9B solves train-part -> data/sft_cot.jsonl
    modal run finetune_app.py --stage train       # LoRA SFT -> /models volume + models/gemma-cot-lora/
    modal run finetune_app.py --stage eval        # val (306) -> results/gemma_lora_cot.jsonl
    modal run finetune_app.py --stage test        # test (3561) -> submission.csv (NOT submitted)
    modal run finetune_app.py --stage all
    add --limit N for a cheap debug run (all paths get a _debug suffix)

The teacher sees only train-part (train.csv minus data/val_ids.csv). Answers are always produced by
the fine-tuned Gemma; our code only extracts the number after "Відповідь:" and normalizes its format.
"""
from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import modal

from src.common import (
    ROOT, SYSTEM_COT, extract_answer, load_csv, load_train, load_val_ids, normalize,
    prompt_zero_cot, write_submission,
)

VLLM_VERSION = "0.33.0"
BASE_MODEL = "google/gemma-3-4b-it"
TEACHER = "Qwen/Qwen3.5-9B"
MAX_TOKENS = 1024
SEED = 42
TEACHER_SAMPLES = 4            # + 1 greedy
TEACHER_TEMPERATURE = 0.7
MAX_SOLUTIONS_PER_PROBLEM = 2

LORA = dict(r=16, alpha=32, dropout=0.05,
            target=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
TRAIN = dict(lr=2e-4, epochs=2, micro_batch=4, grad_accum=4, max_len=1024, warmup_frac=0.03)

MODELS_DIR = "/models"

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface-hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/root/.cache/huggingface"})
    .add_local_python_source("src")
)
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.15.0", "transformers==5.24.1", "peft==0.22.0", "accelerate==1.16.0", "pillow==13.0.0",
                    "huggingface-hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/root/.cache/huggingface"})
    .add_local_python_source("src")
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
models_vol = modal.Volume.from_name("hw4-models", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache, MODELS_DIR: models_vol}
SECRETS = [modal.Secret.from_name("huggingface-secret")]

app = modal.App("hw4-finetune")


def _load_llm(model_id: str, gpu_mem: float = 0.90):
    import vllm

    return vllm.LLM(model=model_id, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=gpu_mem,
                    limit_mm_per_prompt={"image": 0}, seed=SEED)


# ---------------------------------------------------------------- remote: teacher

@app.function(image=vllm_image, gpu="L40S", volumes=VOLUMES, secrets=SECRETS, timeout=60 * 60)
def teacher_generate(items: list[dict], n: int, temperature: float) -> list[dict]:
    """items: [{id, messages}]. Returns greedy + n sampled completions per item (truncated ones dropped)."""
    import vllm

    llm = _load_llm(TEACHER, gpu_mem=0.92)
    convs = [it["messages"] for it in items]
    kw = {"chat_template_kwargs": {"enable_thinking": False}}
    greedy = llm.chat(convs, vllm.SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS), **kw)
    sampled = llm.chat(convs, vllm.SamplingParams(n=n, temperature=temperature, top_p=0.95,
                                                  max_tokens=MAX_TOKENS, seed=SEED), **kw)
    out = []
    for it, g, s in zip(items, greedy, sampled):
        sols = [o.text.strip() for o in [*g.outputs, *s.outputs] if o.finish_reason == "stop"]
        out.append({"id": it["id"], "solutions": sols})
    return out


# ---------------------------------------------------------------- remote: LoRA SFT

@app.function(image=train_image, gpu="L40S", volumes=VOLUMES, secrets=SECRETS, timeout=2 * 60 * 60)
def train_lora(examples: list[dict], run_name: str, epochs: int) -> dict:
    """examples: [{messages}] (system, user, assistant). Saves adapter + merged model to the volume."""
    import math

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

    torch.manual_seed(SEED)
    random.seed(SEED)
    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    tok = processor.tokenizer
    if not getattr(tok, "chat_template", None):
        tok.chat_template = processor.chat_template

    # --- tokenize: loss only on the assistant turn (incl. <end_of_turn>)
    data, n_trunc = [], 0
    for ex in examples:
        prompt = tok.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(ex["messages"], tokenize=False)
        assert full.startswith(prompt), "chat template is not prefix-consistent"
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
        ids = (p_ids + c_ids)[: TRAIN["max_len"]]
        labels = ([-100] * len(p_ids) + c_ids)[: TRAIN["max_len"]]
        n_trunc += len(p_ids) + len(c_ids) > TRAIN["max_len"]
        data.append((ids, labels))
    print(f"{len(data)} examples, truncated {n_trunc}, mean len {sum(len(d[0]) for d in data) / len(data):.0f}")
    print("Example completion:", repr(tok.decode([t for t in data[0][1] if t != -100])[:300]))

    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=torch.bfloat16,
                                                        attn_implementation="sdpa").to("cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=LORA["r"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"],
                     target_modules=LORA["target"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    mb, ga = TRAIN["micro_batch"], TRAIN["grad_accum"]
    steps_per_epoch = math.ceil(len(data) / (mb * ga))
    total_steps = steps_per_epoch * epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=TRAIN["lr"],
                            weight_decay=0.0, betas=(0.9, 0.999))
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(TRAIN["warmup_frac"] * total_steps)), total_steps)
    pad = tok.pad_token_id

    def collate(batch):
        L = max(len(b[0]) for b in batch)
        ids = torch.full((len(batch), L), pad, dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            ids[i, : len(x)], lab[i, : len(y)], att[i, : len(x)] = torch.tensor(x), torch.tensor(y), 1
        return ids.cuda(), lab.cuda(), att.cuda()

    log, step, t0 = [], 0, time.time()
    model.train()
    for epoch in range(epochs):
        order = list(range(len(data)))
        random.shuffle(order)
        for s in range(steps_per_epoch):
            idx = order[s * mb * ga: (s + 1) * mb * ga]
            if not idx:
                break
            n_tok = sum(sum(t != -100 for t in data[i][1][1:]) for i in idx)  # tokens contributing to loss
            loss_sum = 0.0
            for k in range(0, len(idx), mb):
                ids, lab, att = collate([data[i] for i in idx[k: k + mb]])
                logits = model(input_ids=ids, attention_mask=att,
                               token_type_ids=torch.zeros_like(ids)).logits[:, :-1].float()
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100,
                    reduction="sum") / n_tok
                loss.backward()
                loss_sum += loss.item()
                del logits, loss
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.append({"step": step, "epoch": epoch, "loss": round(loss_sum, 4), "grad_norm": round(gn, 3),
                        "lr": sched.get_last_lr()[0]})
            if step % 10 == 0 or step == 1 or step == total_steps:
                print(f"step {step}/{total_steps} epoch {epoch} loss {loss_sum:.4f} gn {gn:.2f} "
                      f"({time.time() - t0:.0f}s)")

    adapter_dir = Path(MODELS_DIR) / run_name
    merged_dir = Path(MODELS_DIR) / f"{run_name}-merged"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)
    try:
        from transformers import GenerationConfig
        GenerationConfig.from_pretrained(BASE_MODEL).save_pretrained(merged_dir)
    except Exception as e:  # noqa: BLE001
        print("no generation_config:", e)
    models_vol.commit()

    files = {p.name: p.read_bytes() for p in adapter_dir.iterdir() if p.is_file()}
    return {"log": log, "train_time_s": time.time() - t0, "n_examples": len(data), "n_truncated": n_trunc,
            "files": files}


# ---------------------------------------------------------------- remote: inference with the tuned model

@app.function(image=vllm_image, gpu=["L4", "A10", "L40S"], volumes=VOLUMES, secrets=SECRETS, timeout=60 * 60)
def generate(model_dir: str, items: list[dict]) -> dict:
    import vllm

    models_vol.reload()
    llm = _load_llm(f"{MODELS_DIR}/{model_dir}")
    t0 = time.time()
    outs = llm.chat([it["messages"] for it in items], vllm.SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS))
    dt = time.time() - t0
    rows = [{"id": it["id"], "output": o.outputs[0].text, "n_tokens": len(o.outputs[0].token_ids),
             "raw_pred": extract_answer(o.outputs[0].text)} for it, o in zip(items, outs)]
    print(f"{len(items)} prompts in {dt:.1f}s")
    return {"time_s": dt, "rows": rows}


# ---------------------------------------------------------------- local orchestration

def _sfx(limit: int) -> str:
    return "_debug" if limit else ""


def _answer_line_ok(sol: str) -> bool:
    lines = [l for l in sol.replace("**", "").replace("$", "").splitlines() if l.strip()]
    return bool(lines) and lines[-1].strip().lower().startswith("відповідь")


def run_teacher(train_part: list[dict], val_ids: set[str], limit: int) -> None:
    rows = sorted(train_part, key=lambda r: r["id"])
    if limit:
        rows = random.Random(SEED).sample(rows, limit)
    print(f"Teacher {TEACHER}: {len(rows)} train-part problems x (1 greedy + {TEACHER_SAMPLES} samples)")
    res = teacher_generate.remote([{"id": r["id"], "messages": prompt_zero_cot(r["statement"])} for r in rows],
                                  TEACHER_SAMPLES, TEACHER_TEMPERATURE)
    sols = {x["id"]: x["solutions"] for x in res}

    out, solved, per_skill, failed = [], 0, defaultdict(lambda: [0, 0]), []
    n_cand = n_ok = 0
    for r in rows:
        kept = []
        for s in sols[r["id"]]:
            n_cand += 1
            if normalize(extract_answer(s)) == r["answer"] and _answer_line_ok(s):
                n_ok += 1
                if s not in kept and len(kept) < MAX_SOLUTIONS_PER_PROBLEM:
                    kept.append(s)
        per_skill[r["skill"]][1] += 1
        if kept:
            solved += 1
            per_skill[r["skill"]][0] += 1
        else:
            failed.append(r["id"])
        for s in kept:
            assert r["id"] not in val_ids
            out.append({"id": r["id"], "skill": r["skill"], "messages": [
                *prompt_zero_cot(r["statement"]), {"role": "assistant", "content": s}]})

    path = ROOT / "data" / f"sft_cot{_sfx(limit)}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for ex in out:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Verified completions: {n_ok}/{n_cand}; problems solved: {solved}/{len(rows)}; "
          f"SFT examples: {len(out)} -> {path.relative_to(ROOT)}")
    print("Coverage per skill (solved/total):",
          ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(per_skill.items())))
    print(f"Unsolved ids ({len(failed)}): {failed[:30]}{' ...' if len(failed) > 30 else ''}")


def write_model_card(run_dir: Path, meta: dict) -> None:
    acc = meta.get("val_accuracy")
    acc_s = f"{acc:.4f} ({meta.get('val_correct')}/{meta.get('val_n')})" if acc is not None else "TBD"
    card = f"""---
base_model: {BASE_MODEL}
library_name: peft
language: [uk]
tags: [lora, math, ukrainian, gemma3]
---

# Gemma-3-4B-it — LoRA for grade-5 math in Ukrainian (CoT)

**DRAFT — not published yet.**

- **Base model:** `{BASE_MODEL}`
- **Task:** grade-5 math word problems in Ukrainian (UCU AI 2026, HW4). The model answers with a
  step-by-step solution ending with `Відповідь: <число>`.
- **Training data:** {meta.get('n_examples', '?')} solutions written by the teacher `{TEACHER}`
  (thinking off, zero-shot CoT prompt, 1 greedy + {TEACHER_SAMPLES} samples at T={TEACHER_TEMPERATURE})
  for problems from the train part of `train.csv` (the 20% validation split excluded). Only solutions
  whose final answer matches the reference answer were kept (≤{MAX_SOLUTIONS_PER_PROBLEM} per problem).
  No test data and no proprietary models were used.
- **Training setup:** LoRA r={LORA['r']}, alpha={LORA['alpha']}, dropout={LORA['dropout']}, on q/k/v/o/gate/up/down
  of the language model; lr {TRAIN['lr']} (cosine, {int(TRAIN['warmup_frac'] * 100)}% warm-up), {meta.get('epochs', TRAIN['epochs'])} epochs,
  effective batch {TRAIN['micro_batch'] * TRAIN['grad_accum']}, max length {TRAIN['max_len']}, bf16, loss on the
  assistant turn only, seed {SEED}. GPU: NVIDIA L40S (Modal). Training time: {meta.get('train_time_s', 0) / 60:.1f} min.
- **Validation accuracy** (306 problems, stratified 20% of train.csv, greedy, vLLM bf16): **{acc_s}**.
  Best prompting baseline on the same split: Gemma-3-4B few-shot CoT 0.9118; zero-shot CoT 0.8203.
"""
    (run_dir / "README.md").write_text(card, encoding="utf-8")


def run_train(limit: int) -> None:
    path = ROOT / "data" / f"sft_cot{_sfx(limit)}.jsonl"
    examples = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    epochs = TRAIN["epochs"]
    if limit:
        examples, epochs = examples[:limit], 1
    run_name = f"gemma-cot-lora{_sfx(limit)}"
    print(f"Training {run_name} on {len(examples)} examples, {epochs} epoch(s)")
    res = train_lora.remote([{"messages": e["messages"]} for e in examples], run_name, epochs)

    run_dir = ROOT / "models" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, data in res["files"].items():
        (run_dir / name).write_bytes(data)
    meta = {k: res[k] for k in ("train_time_s", "n_examples", "n_truncated")} | {"epochs": epochs}
    (run_dir / "train_log.json").write_text(json.dumps({**meta, "log": res["log"]}, indent=1), encoding="utf-8")
    write_model_card(run_dir, meta)
    print(f"Done in {res['train_time_s'] / 60:.1f} min; final loss {res['log'][-1]['loss']}; "
          f"adapter -> {run_dir.relative_to(ROOT)}")


def run_eval(val: list[dict], limit: int) -> None:
    run_name = f"gemma-cot-lora{_sfx(limit)}"
    res = generate.remote(f"{run_name}-merged",
                          [{"id": r["id"], "messages": prompt_zero_cot(r["statement"])} for r in val])
    by_id = {r["id"]: r for r in val}
    path = ROOT / "results" / f"gemma_lora_cot{_sfx(limit)}.jsonl"
    correct = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in res["rows"]:
            gold = by_id[row["id"]]
            pred = normalize(row["raw_pred"])
            ok = pred == gold["answer"]
            correct += ok
            f.write(json.dumps({**row, "model": "gemma_lora", "strategy": "zero_cot", "skill": gold["skill"],
                                "pred": pred, "gold": gold["answer"], "correct": ok,
                                "strategy_time_s": res["time_s"]}, ensure_ascii=False) + "\n")
    n = len(res["rows"])
    acc = correct / n
    print(f"gemma_lora zero_cot acc={acc:.4f} ({correct}/{n}) time={res['time_s']:.0f}s -> {path.relative_to(ROOT)}")
    print("Reference on the same split: gemma few_cot 0.9118 | gemma zero_cot 0.8203 | mamay pot 0.8824")

    run_dir = ROOT / "models" / run_name
    log_path = run_dir / "train_log.json"
    if log_path.exists():
        meta = json.loads(log_path.read_text(encoding="utf-8"))
        meta.pop("log", None)
        write_model_card(run_dir, meta | {"val_accuracy": acc, "val_correct": correct, "val_n": n})


def run_test(limit: int) -> None:
    run_name = f"gemma-cot-lora{_sfx(limit)}"
    test = load_csv(ROOT / "test.csv")
    if limit:
        test = test[:limit]
    res = generate.remote(f"{run_name}-merged",
                          [{"id": r["id"], "messages": prompt_zero_cot(r["statement"])} for r in test])
    out_dir = ROOT / "results" / "test"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"gemma_lora_cot_test{_sfx(limit)}.jsonl", "w", encoding="utf-8") as f:
        for row in res["rows"]:
            f.write(json.dumps({**row, "pred": normalize(row["raw_pred"])}, ensure_ascii=False) + "\n")
    print(f"Test inference: {len(res['rows'])} rows in {res['time_s']:.0f}s")
    if limit:
        print("Debug run: submission.csv not written.")
        return
    preds = {row["id"]: row["raw_pred"] for row in res["rows"]}
    assert len(preds) == 3561, len(preds)
    sub = ROOT / "submission.csv"
    n_fb = write_submission(preds, sub)
    answers = Counter(r["answer"] for r in load_csv(sub))
    print(f"submission.csv written: {sum(answers.values())} rows, fallback '0' for {n_fb} rows; "
          f"most common answers: {answers.most_common(5)}  (NOT submitted to Kaggle)")


@app.local_entrypoint()
def main(stage: str = "all", limit: int = 0):
    train = load_train()
    val_ids = load_val_ids()
    train_part = [r for r in train if r["id"] not in val_ids]
    val = [r for r in train if r["id"] in val_ids]
    if limit:
        val = val[:limit]
    stages = ["teacher", "train", "eval", "test"] if stage == "all" else stage.split(",")
    for s in stages:
        print(f"===== stage: {s} =====")
        {"teacher": lambda: run_teacher(train_part, val_ids, limit),
         "train": lambda: run_train(limit),
         "eval": lambda: run_eval(val, limit),
         "test": lambda: run_test(limit)}[s]()
