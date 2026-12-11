"""Recompute Table 1 phoneme error rates from saved scores. Requires NumPy."""
import argparse
from itertools import groupby
import json
from pathlib import Path

import numpy as np


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, left in enumerate(reference, start=1):
        current = [i]
        for j, right in enumerate(prediction, start=1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def trial_id(row):
    return row["session"], row["block"], row["trial"]


def check_model(folder, scores_file, trials_file, references):
    rows = json.loads((folder / trials_file).read_text())["trials"]
    if len(rows) != len(references) or {trial_id(r) for r in rows} != references.keys():
        raise ValueError(f"Validation IDs differ in {folder.name}")
    with np.load(folder / scores_file, allow_pickle=False) as archive:
        offsets, scores = archive["offsets"], archive["logits"]
        if (scores.ndim != 2 or scores.shape[1] != 41 or not np.isfinite(scores).all()
                or len(offsets) != len(rows) + 1 or offsets[0] != 0 or offsets[-1] != len(scores)):
            raise ValueError(f"Invalid scores or offsets in {folder.name}")
        classes = scores.argmax(axis=1)
    edits = phones = 0
    for i, row in enumerate(rows):
        ref = references[trial_id(row)]
        start, end = offsets[i:i + 2]
        if (ref != row["reference_phoneme_ids"] or start != row["logits_offset"]
                or end - start != row["logits_length"] or end <= start):
            raise ValueError(f"Reference or offset mismatch at {trial_id(row)}")
        prediction = [int(phone) for phone, _ in groupby(classes[start:end]) if phone != 0]
        count = edit_distance(ref, prediction)
        if prediction != row["predicted_phoneme_ids"] or count != row["phoneme_edits"]:
            raise ValueError(f"Prediction or edit count mismatch at {trial_id(row)}")
        edits += count
        phones += len(ref)
    return edits, phones


def check_saved_sequences(folder, trials_file, references):
    """Recompute edits from stored phoneme sequences, without opening logits."""
    rows = json.loads((folder / trials_file).read_text())["trials"]
    if len(rows) != len(references) or {trial_id(r) for r in rows} != references.keys():
        raise ValueError(f"Validation IDs differ in {folder.name}")
    edits = phones = 0
    for row in rows:
        reference = references[trial_id(row)]
        if reference != row["reference_phoneme_ids"]:
            raise ValueError(f"Reference mismatch at {trial_id(row)}")
        count = edit_distance(reference, row["predicted_phoneme_ids"])
        if count != row["phoneme_edits"]:
            raise ValueError(f"Saved edit count mismatch at {trial_id(row)}")
        edits += count
        phones += len(reference)
    return edits, phones


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true",
                        help="Check saved phoneme sequences/edits without NPZ logits.")
    args = parser.parse_args()
    print("Checking saved phoneme sequences (not logits)." if args.metadata_only
          else "Checking greedy CTC decoding directly from saved logits.")
    root = Path(__file__).resolve().parent
    # Reuse existing project outputs; do not duplicate the GRU archive.
    gru = root.parent / "onegram_reranking_1426"
    austin = json.loads((gru / "validation_trials.json").read_text())["trials"]
    refs = {trial_id(row): row["reference_phoneme_ids"] for row in austin}
    if len(refs) != 1426 or len(austin) != len(refs):
        raise ValueError("Expected 1,426 distinct validation trials")
    missing = []
    for model, folder, scores, trials in [
        ("Pretrained GRU", gru, "gru_logits.npz", "validation_trials.json"),
        ("192-channel TCN", root, "tcn_logits.npz", "validation_trials_tcn.json"),
        ("855-channel TCN", root / "run_20261209_matched_c855", "tcn_logits.npz", "validation_trials_tcn.json"),
    ]:
        required = [folder / trials] if args.metadata_only else [folder / scores, folder / trials]
        absent = [str(path) for path in required if not path.is_file()]
        if absent:
            missing.extend(absent)
            print(f"NOT VERIFIED: {model}; missing saved experiment files.")
            continue
        edits, phones = (check_saved_sequences(folder, trials, refs) if args.metadata_only
                         else check_model(folder, scores, trials, refs))
        print(f"{model}: {edits:,} / {phones:,} = {edits / phones:.2%} PER")

    if missing:
        print("\nIncomplete three-model verification. Add the missing files:")
        for path in missing:
            print(path)
        raise SystemExit(2)
