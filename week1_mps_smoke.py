"""Run a GRU training check from a local Jupyter kernel."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from time import perf_counter

import h5py
import numpy as np
import torch
import yaml


SESSION_NAMES = (
    "t15.2023.08.13", "t15.2023.08.18", "t15.2023.08.20", "t15.2023.08.25",
)


def edit_distance(prediction, reference):
    previous = list(range(len(reference) + 1))
    for index, predicted in enumerate(prediction, 1):
        current = [index]
        for column, expected in enumerate(reference, 1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (predicted != expected),
            ))
        previous = current
    return previous[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week1", action="store_true", help="Use four sessions and preprocessing.")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else (100 if args.week1 else 10)
    batch_size = args.batch_size if args.batch_size is not None else (8 if args.week1 else 4)
    session_names = SESSION_NAMES if args.week1 else SESSION_NAMES[:1]
    if steps < 2 or batch_size < len(session_names) or batch_size % len(session_names):
        parser.error("Use at least two steps and a batch size divisible by the number of sessions.")

    if not torch.backends.mps.is_available():
        raise RuntimeError("Run this in the local Jupyter kernel that reported MPS available.")

    from project_paths import configure_project_environment, SOURCE_COMMIT
    project = configure_project_environment(Path(__file__).resolve().parent)
    work = project / "results/gru_training_checks"
    work.mkdir(parents=True, exist_ok=True)
    repo = project / "third_party/nejm-brain-to-text"
    data_dir = project / "hdf5_data_final"
    train_files = [data_dir / name / "data_train.hdf5" for name in session_names]
    val_files = [data_dir / name / "data_val.hdf5" for name in session_names]
    for path in train_files + val_files:
        with h5py.File(path, "r") as data:
            trial = data[next(iter(data))]
            features = trial["input_features"]
            if features.ndim != 2 or features.shape[1] != 512:
                raise ValueError(f"Expected (time, 512) neural features in {path}")
            print(f"{path.parent.name}/{path.name}: {len(data)} trials, example {features.shape}, "
                  f"{trial.attrs['seq_len']} phoneme labels", flush=True)

    if not (repo / "model_training/rnn_model.py").is_file():
        raise FileNotFoundError(f"Missing project-local upstream code: {repo}")

    training_code = repo / "model_training"
    sys.path.insert(0, str(training_code))
    from dataset import BrainToTextDataset, train_test_split_indicies
    from rnn_model import GRUDecoder

    if args.week1:
        from data_augmentations import gauss_smooth

    with (training_code / "rnn_args.yaml").open() as config_file:
        config = yaml.safe_load(config_file)
    model_config = config["model"]
    patch_size = model_config["patch_size"]
    patch_stride = model_config["patch_stride"]
    transform = config["dataset"]["data_transforms"]
    data_seed = config["dataset"]["seed"]
    torch.manual_seed(config["seed"])

    train_trials, _ = train_test_split_indicies(list(map(str, train_files)), test_percentage=0)
    _, val_trials = train_test_split_indicies(list(map(str, val_files)), test_percentage=1)
    train = BrainToTextDataset(
        train_trials, n_batches=steps, days_per_batch=len(session_names),
        batch_size=batch_size, random_seed=data_seed,
    )
    val = BrainToTextDataset(
        val_trials, n_batches=None, split="test", batch_size=batch_size,
    )
    device = torch.device("mps")
    model = GRUDecoder(
        neural_dim=model_config["n_input_features"],
        n_units=model_config["n_units"],
        n_days=len(session_names),
        n_classes=config["dataset"]["n_classes"],
        rnn_dropout=model_config["rnn_dropout"],
        input_dropout=model_config["input_network"]["input_layer_dropout"],
        n_layers=model_config["n_layers"],
        patch_size=patch_size,
        patch_stride=patch_stride,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
    criterion = torch.nn.CTCLoss(blank=0, reduction="none")

    memory_samples = []

    def evaluate_batch(batch):
        features = batch["input_features"].to(device, dtype=torch.float32)
        time_steps = batch["n_time_steps"]
        if args.week1 and model.training:
            features += torch.randn_like(features) * transform["white_noise_std"]
            features += torch.randn(
                (features.shape[0], 1, features.shape[2]), device=device,
            ) * transform["constant_offset_std"]
            cut = np.random.randint(transform["random_cut"])
            features = features[:, cut:, :]
            time_steps = time_steps - cut
        if args.week1 and transform["smooth_data"]:
            features = gauss_smooth(
                features, device,
                smooth_kernel_std=transform["smooth_kernel_std"],
                smooth_kernel_size=transform["smooth_kernel_size"],
            )
        logits = model(features, batch["day_indicies"])
        memory_samples.append(torch.mps.driver_allocated_memory())
        lengths = (time_steps - patch_size) // patch_stride + 1
        # The CPU copy preserves autograd back to the GRU on MPS.
        logits = logits.cpu()
        losses = criterion(
            logits.log_softmax(-1).transpose(0, 1),
            batch["seq_class_ids"].long(), lengths, batch["phone_seq_lens"],
        )
        if not torch.isfinite(losses).all():
            raise RuntimeError("Non-finite CTC loss")
        return losses, logits, lengths

    timings, train_losses = [], []
    model.train()
    for index in range(len(train)):
        start = perf_counter()
        optimizer.zero_grad()
        losses, _, _ = evaluate_batch(train[index])
        loss = losses.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config["grad_norm_clip_value"],
            error_if_nonfinite=True, foreach=False,
        )
        optimizer.step()
        torch.mps.synchronize()
        timings.append(perf_counter() - start)
        memory_samples.append(torch.mps.driver_allocated_memory())
        train_losses.append(loss.item())
        step = index + 1
        if steps <= 10 or step == 1 or step % 10 == 0 or step == steps:
            print(f"Step {step}/{steps}: loss={loss.item():.3f}, {timings[-1]:.2f}s",
                  flush=True)

    model.eval()
    print("Running validation...", flush=True)
    val_start = perf_counter()
    val_loss, edits, reference_count, val_count = 0.0, 0, 0, 0
    with torch.no_grad():
        for index in range(len(val)):
            batch = val[index]
            losses, logits, lengths = evaluate_batch(batch)
            val_loss += losses.sum().item()
            val_count += len(losses)
            for row, prediction in enumerate(logits.argmax(-1)):
                decoded = prediction[:lengths[row]].unique_consecutive()
                decoded = decoded[decoded != 0].tolist()
                reference = batch["seq_class_ids"][row, :batch["phone_seq_lens"][row]].tolist()
                edits += edit_distance(decoded, reference)
                reference_count += len(reference)

    report = {
        "pytorch": torch.__version__,
        "repo_commit": SOURCE_COMMIT,
        "sessions": list(session_names),
        "device": str(device),
        "ctc_device": "cpu",
        "batch_size": batch_size,
        "steps": steps,
        "official_preprocessing": args.week1,
        "train_losses": train_losses,
        "median_step_seconds_after_first": median(timings[1:]),
        "median_step_seconds_after_warmup": median(timings[min(5, steps - 1):]),
        "max_sampled_mps_driver_gib": max(memory_samples) / 2**30,
        "val_seconds": perf_counter() - val_start,
        "val_trials": val_count,
        "val_ctc_loss": val_loss / val_count,
        "val_per": edits / reference_count,
    }
    run = Path(mkdtemp(prefix="gru-mps-", dir=work))
    (run / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save(model.state_dict(), run / "model.pt")
    print(json.dumps(report, indent=2))
    print(f"Saved results: {run}")


if __name__ == "__main__":
    main()
