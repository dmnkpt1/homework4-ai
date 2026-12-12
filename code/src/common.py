"""Shared helpers: data loading, prompts, answer extraction, PoT execution, normalization.

Stdlib only, so the same module runs locally and inside Modal containers.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# ---------------------------------------------------------------- data

def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_train(root: Path = ROOT) -> list[dict]:
    return load_csv(root / "train.csv")


def load_val_ids(root: Path = ROOT) -> set[str]:
    return {r["id"] for r in load_csv(root / "data" / "val_ids.csv")}


# ---------------------------------------------------------------- prompts

FORMAT_RULES = (
    "Формат відповіді: ціле число без пробілів (1220); десятковий дріб через крапку без зайвих нулів (17.7); "
    "звичайний дріб у вигляді a/b, нескоротний (9/10). Без одиниць вимірювання і слів."
)

SYSTEM_COT = (
    "Ти вчитель математики 5 класу. Розв'язуй задачу крок за кроком українською, "
    "ретельно перевіряючи кожне обчислення. "
    f"{FORMAT_RULES} Останній рядок відповіді має бути у вигляді: Відповідь: <число>"
)

SYSTEM_POT = (
    "Ти вчитель математики 5 класу, який розв'язує задачі за допомогою Python. "
    "Прочитай задачу, коротко поясни план, а потім напиши ОДИН блок коду ```python ... ```, "
    "який обчислює відповідь і виводить її через print(). "
    "Якщо в задачі є звичайні дроби, використовуй fractions.Fraction із цілих чисел, наприклад Fraction(3, 4), "
    "і виводь print(Fraction(...)), щоб отримати a/b. Якщо в задачі десяткові дроби, рахуй звичайними числами "
    "і виводь print(round(x, 6)). Ніколи не передавай у Fraction число з плаваючою крапкою. "
    "Не використовуй input() і зовнішні бібліотеки. "
    f"{FORMAT_RULES}"
)


def user_msg(statement: str) -> str:
    return f"Задача: {statement}"


def prompt_zero_cot(statement: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_COT},
        {"role": "user", "content": user_msg(statement)},
    ]


def prompt_few_cot(statement: str, examples: list[dict]) -> list[dict]:
    """examples: [{"statement":..., "solution":...}] — solutions written by the teacher on train-part."""
    msgs = [{"role": "system", "content": SYSTEM_COT}]
    for ex in examples:
        msgs.append({"role": "user", "content": user_msg(ex["statement"])})
        msgs.append({"role": "assistant", "content": ex["solution"]})
    msgs.append({"role": "user", "content": user_msg(statement)})
    return msgs


def prompt_pot(statement: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_POT},
        {"role": "user", "content": user_msg(statement)},
    ]


# ---------------------------------------------------------------- answer extraction

NUM_RE = r"-?\d[\d  ]*(?:[.,]\d+)?(?:\s*/\s*\d+)?"


def extract_answer(text: str) -> str | None:
    """Take the number after the last 'Відповідь:'; fall back to the last number in the text."""
    if not text:
        return None
    text = text.replace("**", "").replace("$", "")
    hits = list(re.finditer(r"Відповідь\s*[:：]\s*(.*)", text, flags=re.IGNORECASE))
    if hits:
        m = re.search(NUM_RE, hits[-1].group(1))
        if m:
            return m.group(0)
    nums = re.findall(NUM_RE, text)
    return nums[-1] if nums else None


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", flags=re.DOTALL)
    return blocks[-1] if blocks else None


def run_pot(code: str, timeout: float = 5.0) -> str | None:
    """Execute model-written code in a separate interpreter; return the last printed line."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = f.name
    try:
        out = subprocess.run(
            [sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return None
    finally:
        Path(path).unlink(missing_ok=True)
    lines = [l.strip() for l in out.stdout.strip().splitlines() if l.strip()]
    return lines[-1] if lines else None


# ---------------------------------------------------------------- normalization (format only)

def normalize(ans: str | None) -> str | None:
    """Rewrite a number into canonical form: 1220 / 17.7 / 9/10. Never computes the answer itself."""
    if ans is None:
        return None
    s = str(ans).strip().replace(" ", "").replace(" ", "").replace(" ", "").replace(",", ".")
    m = re.search(r"-?\d+(?:\.\d+)?(?:/-?\d+(?:\.\d+)?)?", s)
    if not m:
        return None
    s = m.group(0)
    try:
        if "/" in s:
            num, den = s.split("/")
            fr = Fraction(Fraction(num), Fraction(den))
            return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"
        if "." in s:
            v = round(float(s), 10)
            if v == int(v):
                return str(int(v))
            return f"{v:.10f}".rstrip("0").rstrip(".")
        return str(int(s))
    except (ValueError, ZeroDivisionError):
        return None


def typical_error_values(row: dict) -> set[str]:
    try:
        errs = json.loads(row.get("typical_errors") or "[]")
    except json.JSONDecodeError:
        return set()
    return {normalize(e.get("value")) for e in errs if e.get("value") is not None} - {None}


# ---------------------------------------------------------------- submission

CANON_RE = re.compile(r"^-?\d+(?:\.\d*[1-9])?$|^-?\d+/\d+$")


def write_submission(preds: dict[str, str | None], path: Path, root: Path = ROOT) -> int:
    """Write id,answer in sample_submission order; missing/None -> "0". Returns the fallback count."""
    ids = [r["id"] for r in load_csv(root / "sample_submission.csv")]
    assert len(ids) == len(set(ids)), "duplicate ids in sample_submission"
    unknown = set(preds) - set(ids)
    assert not unknown, f"{len(unknown)} predicted ids are not in sample_submission"
    n_fallback = 0
    rows = []
    for i in ids:
        ans = normalize(preds.get(i))
        if ans is None:
            ans, n_fallback = "0", n_fallback + 1
        assert CANON_RE.match(ans), f"non-canonical answer {ans!r} for {i}"
        rows.append((i, ans))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        w.writerows(rows)
    return n_fallback
