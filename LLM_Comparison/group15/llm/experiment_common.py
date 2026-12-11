"""Dataset/scoring contracts shared by preparation and evaluation. No network calls."""
import hashlib
import json
import math
import re
from pathlib import Path


MODELS = {"qwen": "Qwen/Qwen2.5-0.5B", "opt": "facebook/opt-6.7b"}


def normalize(text):
    """Exact text normalization from the supplied evaluate_model_helpers.py."""
    text = re.sub(r"[^a-zA-Z\- \']", "", text)
    text = text.replace("- ", " ").lower().replace("--", "").replace(" '", "'")
    return " ".join(text.strip().split())


def word_edits(reference, prediction):
    row = list(range(len(prediction) + 1))
    for i, x in enumerate(reference, 1):
        new = [i]
        for j, y in enumerate(prediction, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = new
    return row[-1]


def trial_id(row):
    return f"{row['session']}/{int(row['block'])}/{int(row['trial'])}"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_candidates(path):
    frozen = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = frozen["trials"]
    if not rows or len({trial_id(r) for r in rows}) != len(rows):
        raise ValueError("Candidates must contain nonempty, unique trial records")
    scale = float(frozen["summary"]["acoustic_scale"])
    if not math.isfinite(scale):
        raise ValueError("Nonfinite acoustic scale")
    for row in rows:
        if not normalize(row["reference_text"]):
            raise ValueError(f"Missing reference for {trial_id(row)}")
        for c in row["candidates"]:
            if not isinstance(c["text"], str) or not c["text"].strip():
                raise ValueError("Candidates must be nonempty strings")
            if not all(math.isfinite(float(c[k])) for k in ("acoustic_score", "ngram_score")):
                raise ValueError("Nonfinite candidate score")
    return frozen


def choose(row, acoustic_scale, alpha=0.0, lm_scores=None, top_k=None):
    """Preserve frozen generator ordering for top-K and deterministic ties."""
    candidates = row["candidates"][:top_k]
    if not candidates:
        return "", None
    if lm_scores is None:
        if alpha:
            raise ValueError("Neural scores are required when alpha is nonzero")
        lm_scores = [0.0] * len(candidates)
    if len(lm_scores) < len(candidates) or not all(math.isfinite(x) for x in lm_scores):
        raise ValueError("Missing or nonfinite neural scores")
    scores = [acoustic_scale * c["acoustic_score"] + (1-alpha)*c["ngram_score"] + alpha*l
              for c, l in zip(candidates, lm_scores)]
    selected = max(range(len(scores)), key=scores.__getitem__)
    return candidates[selected]["text"], selected + 1
