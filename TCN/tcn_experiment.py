"""ECE 661: causal TCN / released GRU comparison on the official T15 split.

TCN design: Bai, Kolter & Koltun (2018), https://arxiv.org/abs/1803.01271.
Data/GRU: Neuroprosthetics-Lab/nejm-brain-to-text, commit
980a5b7e96392210edf976d76bdb5d15d2e0e62b. This is an adaptation, not
a reproduction of the TCN paper's benchmark experiments.
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import editdistance
import h5py
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.ndimage import gaussian_filter1d
from torch import nn
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.data import DataLoader, Dataset, Sampler

PHONEMES = ['BLANK','AA','AE','AH','AO','AW','AY','B','CH','D','DH','EH',
            'ER','EY','F','G','HH','IH','IY','JH','K','L','M','N','NG','OW',
            'OY','P','R','S','SH','T','TH','UH','UW','V','W','Y','Z','ZH',' | ']
SOURCE_COMMIT = '980a5b7e96392210edf976d76bdb5d15d2e0e62b'


@dataclass
class Config:
    channels: int = 192
    blocks: int = 6
    kernel: int = 3
    dropout: float = 0.2
    input_dropout: float = 0.2
    patch_size: int = 14
    patch_stride: int = 4
    batch_size: int = 16
    days_per_batch: int = 4
    total_steps: int = 30000
    warmup_steps: int = 500
    learning_rate: float = 0.002
    min_learning_rate: float = 0.0001
    weight_decay: float = 0.001
    white_noise_std: float = 1.0
    constant_offset_std: float = 0.2
    random_cut: int = 3
    grad_clip: float = 10.0
    validate_every: int = 1000
    save_every: int = 250
    log_every: int = 50
    max_training_hours: float = 3.0
    seed: int = 10
    workers: int = 2
    eval_batch_size: int = 8


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def decode_ctc(logits):
    """Collapse consecutive repeats FIRST, then remove CTC blanks."""
    ids = logits.argmax(-1)
    if isinstance(ids, torch.Tensor):
        ids = torch.unique_consecutive(ids).cpu().tolist()
    else:
        ids = ids[np.r_[True, ids[1:] != ids[:-1]]].tolist() if len(ids) else []
    return [int(i) for i in ids if i != 0]


def gaussian_kernel():
    # Exact kernel construction in the official data_augmentations.py.
    impulse = np.zeros(100, dtype=np.float32)
    impulse[50] = 1
    kernel = gaussian_filter1d(impulse, 2)
    kernel = kernel[kernel > 0.01]
    return torch.from_numpy(kernel / kernel.sum())


def smooth_valid(x):
    kernel = gaussian_kernel().to(device=x.device, dtype=x.dtype)
    return F.conv1d(x.transpose(1, 2), kernel[None, None].expand(512, 1, -1),
                    groups=512).transpose(1, 2)


def output_lengths(lengths, cfg):
    return (lengths - (len(gaussian_kernel()) - 1) - cfg.patch_size) // cfg.patch_stride + 1


def output_end_frames(length, cfg):
    # Output 0 consumes raw input frames 0..21: 9-frame valid smoothing
    # followed by a 14-frame valid patch. Later outputs advance by 4 frames.
    first = len(gaussian_kernel()) - 1 + cfg.patch_size - 1
    return first + np.arange(length) * cfg.patch_stride


def text_value(x):
    return x.decode('utf-8') if isinstance(x, bytes) else str(x)


def index_split(data_dir, sessions, split):
    records = []
    for day, session in enumerate(sessions):
        path = Path(data_dir) / session / f'data_{split}.hdf5'
        if not path.exists():
            continue
        with h5py.File(path, 'r') as file:
            for key in sorted(file.keys()):
                g = file[key]
                if 'seq_class_ids' not in g:
                    raise ValueError(f'No target phonemes in {path}:{key}')
                frames = int(g.attrs['n_time_steps'])
                target = g['seq_class_ids'][:int(g.attrs['seq_len'])].astype(np.int64)
                if g['input_features'].shape != (frames, 512):
                    raise ValueError(f'Unexpected input shape: {path}:{key}')
                if not len(target) or np.any(target <= 0) or np.any(target >= 41):
                    raise ValueError(f'Invalid CTC target: {path}:{key}')
                records.append(dict(file=str(path), key=key, day=day,
                    session=session, block=int(g.attrs['block_num']),
                    trial=int(g.attrs['trial_num']), input_frames=frames,
                    reference_text=text_value(g.attrs.get('sentence_label', '')),
                    reference_phoneme_ids=target.tolist()))
    ids = [(r['session'], r['block'], r['trial']) for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f'Duplicate trial IDs in {split}')
    return records


class Trials(Dataset):
    def __init__(self, records):
        self.records = records
        self.handles = {}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        if r['file'] not in self.handles:
            self.handles[r['file']] = h5py.File(r['file'], 'r')
        x = self.handles[r['file']][r['key']]['input_features'][:].astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f'Nonfinite input in {r["file"]}:{r["key"]}')
        return torch.from_numpy(x), torch.tensor(r['reference_phoneme_ids']), r['day'], i


def collate(batch):
    xs, ys, days, indices = zip(*batch)
    return (nn.utils.rnn.pad_sequence(xs, batch_first=True),
            nn.utils.rnn.pad_sequence(ys, batch_first=True),
            torch.tensor([len(x) for x in xs]), torch.tensor([len(y) for y in ys]),
            torch.tensor(days), indices)


class DayBatches(Sampler):
    """Balanced session sampling, matching the baseline's 4 days per batch idea."""
    def __init__(self, records, cfg, first_step):
        self.by_day = {}
        for i, r in enumerate(records):
            self.by_day.setdefault(r['day'], []).append(i)
        self.cfg, self.first_step = cfg, first_step

    def __len__(self):
        return self.cfg.total_steps - self.first_step

    def __iter__(self):
        for step in range(self.first_step, self.cfg.total_steps):
            rng = np.random.default_rng(self.cfg.seed + step)
            days = rng.choice(list(self.by_day), self.cfg.days_per_batch, replace=False)
            yield [int(rng.choice(self.by_day[days[i % len(days)]]))
                   for i in range(self.cfg.batch_size)]


class CausalConv(nn.Module):
    def __init__(self, channels, kernel, dilation):
        super().__init__()
        self.context = (kernel - 1) * dilation
        self.conv = weight_norm(nn.Conv1d(channels, channels, kernel, dilation=dilation))

    def forward(self, x):
        return self.conv(F.pad(x, (self.context, 0)))

    def stream(self, x, previous):
        if previous is None:
            previous = x.new_zeros(x.shape[0], x.shape[1], self.context)
        joined = torch.cat((previous, x), dim=-1)
        return self.conv(joined), joined[:, :, -self.context:].detach()


class TemporalBlock(nn.Module):
    def __init__(self, channels, kernel, dilation, dropout):
        super().__init__()
        self.conv1 = CausalConv(channels, kernel, dilation)
        self.conv2 = CausalConv(channels, kernel, dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.dropout(F.relu(self.conv1(x)))
        y = self.dropout(F.relu(self.conv2(y)))
        return F.relu(x + y)

    def stream(self, x, state):
        a, sa = self.conv1.stream(x, state[0])
        b, sb = self.conv2.stream(F.relu(a), state[1])
        return F.relu(x + F.relu(b)), (sa, sb)


class TCNDecoder(nn.Module):
    def __init__(self, n_days, cfg):
        super().__init__()
        self.cfg = cfg
        self.day_weights = nn.Parameter(torch.eye(512).repeat(n_days, 1, 1))
        self.day_biases = nn.Parameter(torch.zeros(n_days, 512))
        self.input_dropout = nn.Dropout(cfg.input_dropout)
        # Flattening 14 x 512 inputs into a linear projection is equivalent
        # to this valid temporal convolution, with fewer temporary tensors.
        self.patch = nn.Conv1d(512, cfg.channels, cfg.patch_size, stride=cfg.patch_stride)
        self.blocks = nn.ModuleList([TemporalBlock(cfg.channels, cfg.kernel, 2**i,
                                                  cfg.dropout) for i in range(cfg.blocks)])
        self.out = nn.Conv1d(cfg.channels, 41, 1)

    def adapt(self, x, days):
        x = torch.bmm(x, self.day_weights[days]) + self.day_biases[days, None]
        return self.input_dropout(F.softsign(x))

    def forward(self, x, days):
        x = self.adapt(smooth_valid(x), days).transpose(1, 2)
        x = F.relu(self.patch(x))
        for block in self.blocks:
            x = block(x)
        return self.out(x).transpose(1, 2)

    def new_stream(self):
        return dict(raw=None, patch=None, blocks=[(None, None) for _ in self.blocks])

    @torch.inference_mode()
    def stream_chunk(self, x, day, state):
        """Exact cached inference; only newly arrived frames are consumed."""
        if self.training:
            raise RuntimeError('Streaming requires eval mode')
        raw = x if state['raw'] is None else torch.cat((state['raw'], x), 1)
        k = len(gaussian_kernel())
        if raw.shape[1] < k:
            state['raw'] = raw
            return None
        smoothed = smooth_valid(raw)
        state['raw'] = raw[:, -(k - 1):].detach()
        adapted = self.adapt(smoothed, torch.tensor([day], device=x.device))
        patches = adapted if state['patch'] is None else torch.cat((state['patch'], adapted), 1)
        if patches.shape[1] < self.cfg.patch_size:
            state['patch'] = patches
            return None
        z = F.relu(self.patch(patches.transpose(1, 2)))
        state['patch'] = patches[:, z.shape[2] * self.cfg.patch_stride:].detach()
        for i, block in enumerate(self.blocks):
            z, state['blocks'][i] = block.stream(z, state['blocks'][i])
        return self.out(z).transpose(1, 2)


class GRUWrapper(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, x, days):
        return self.original(smooth_valid(x), days)


def load_gru(baseline_dir, device):
    path = Path(baseline_dir)
    args = yaml.safe_load((path / 'checkpoint/args.yaml').read_text())
    project = Path(__file__).resolve().parents[1]
    code_path = project / 'third_party/nejm-brain-to-text/model_training/rnn_model.py'
    if not code_path.is_file():
        raise FileNotFoundError(f'Missing bundled GRU source: {code_path}')
    spec = importlib.util.spec_from_file_location('official_gru', code_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    m = args['model']
    model = module.GRUDecoder(neural_dim=m['n_input_features'], n_units=m['n_units'],
        n_days=len(args['dataset']['sessions']), n_classes=args['dataset']['n_classes'],
        rnn_dropout=m['rnn_dropout'], input_dropout=m['input_network']['input_layer_dropout'],
        n_layers=m['n_layers'], patch_size=m['patch_size'], patch_stride=m['patch_stride'])
    checkpoint = torch.load(path / 'checkpoint/best_checkpoint', map_location='cpu', weights_only=False)
    state = {k.replace('module.', '').replace('_orig_mod.', ''): v
             for k, v in checkpoint['model_state_dict'].items()}
    model.load_state_dict(state, strict=True)
    return GRUWrapper(model).to(device).eval(), args


def evaluate(model, records, cfg, device, export_dir=None, prefix='tcn'):
    model.eval()
    loader = DataLoader(Trials(records), batch_size=cfg.eval_batch_size,
                        collate_fn=collate, num_workers=cfg.workers, pin_memory=True)
    rows, arrays, offsets = [], [], [0]
    start = time.perf_counter()
    with torch.inference_mode():
        for x, y, lengths, target_lengths, days, indices in loader:
            logits = model(x.to(device), days.to(device)).float().cpu()
            for b, index in enumerate(indices):
                r = records[index]
                length = int(output_lengths(lengths[b], cfg))
                a = logits[b, :length].numpy()
                prediction = decode_ctc(a)
                rows.append({k: r[k] for k in ('session', 'block', 'trial', 'reference_text',
                                               'reference_phoneme_ids', 'input_frames')})
                rows[-1].update(predicted_phoneme_ids=prediction,
                    logits_offset=offsets[-1], logits_length=length,
                    phoneme_edits=editdistance.eval(prediction, r['reference_phoneme_ids']))
                offsets.append(offsets[-1] + length)
                if export_dir is not None:
                    arrays.append(a)
    summary = dict(trial_count=len(rows), split='val',
        phoneme_edits=sum(r['phoneme_edits'] for r in rows),
        reference_phonemes=sum(len(r['reference_phoneme_ids']) for r in rows),
        device=str(device), precision='float32', seconds=time.perf_counter() - start,
        ctc_decoding='collapse consecutive repeats, then remove blank=0',
        logit_layout='raw PyTorch class order; concatenated time rows and offsets',
        first_output_available_raw_frame=int(output_end_frames(1, cfg)[0]),
        output_stride_raw_frames=cfg.patch_stride)
    summary['per'] = summary['phoneme_edits'] / summary['reference_phonemes']
    if export_dir is not None:
        directory = Path(export_dir)
        np.savez_compressed(directory / f'{prefix}_logits.npz',
            logits=np.concatenate(arrays), offsets=np.asarray(offsets, dtype=np.int64),
            phonemes=np.asarray(PHONEMES))
        filename = 'validation_trials_tcn.json' if prefix == 'tcn' else 'validation_trials_gru_colab.json'
        atomic_json(directory / filename, dict(summary=summary, trials=rows))
    return summary


def verify_causality(model, cfg, device):
    model.eval()
    x = torch.randn(1, 300, 512, device=device)
    changed = x.clone()
    cut = 153
    changed[:, cut:] += 20 * torch.randn_like(changed[:, cut:])
    with torch.inference_mode():
        full = model(x, torch.tensor([0], device=device))
        alternate = model(changed, torch.tensor([0], device=device))
        count = int(np.sum(output_end_frames(full.shape[1], cfg) < cut))
        error = (full[:, :count] - alternate[:, :count]).abs().max().item()
        torch.testing.assert_close(full[:, :count], alternate[:, :count], rtol=1e-5, atol=1e-5)
        for chunk in [1, 4, 17, 51]:
            state, outputs = model.new_stream(), []
            for start in range(0, x.shape[1], chunk):
                z = model.stream_chunk(x[:, start:start + chunk], 0, state)
                if z is not None:
                    outputs.append(z)
            streamed = torch.cat(outputs, 1)
            torch.testing.assert_close(full, streamed, rtol=2e-4, atol=2e-4)
    return dict(future_perturbation_max_error=error, compared_outputs=count,
                cached_stream_matches_full=True, tested_chunk_frames=[1, 4, 17, 51],
                first_output_available_raw_frame=int(output_end_frames(1, cfg)[0]),
                preprocessing='official valid Gaussian smoothing, outputs timestamped at right edge')


def smoke_test(model, records, cfg, device):
    seed_everything(cfg.seed + 1)
    batch = collate([Trials(records)[i] for i in range(2)])
    x, y, lengths, target_lengths, days, _ = batch
    x, y, days = x.to(device), y.to(device), days.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    losses = []
    model.eval()  # disable dropout for this finite-gradient / small-batch loss check
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, days)
        loss = F.ctc_loss(logits.float().log_softmax(-1).transpose(0, 1), y,
            output_lengths(lengths, cfg), target_lengths, blank=0, reduction='none').mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite smoke-test loss')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    if not losses[-1] < losses[0]:
        raise AssertionError(f'Small-batch loss failed to decrease: {losses}')
    return dict(losses=losses, finite_gradients=True, loss_decreased=True)


def save_checkpoint(path, model, optimizer, scaler, step, best_per, history, cfg, sessions):
    payload = dict(model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
        scaler_state_dict=scaler.state_dict(), step=step, best_per=best_per, history=history,
        config=asdict(cfg), sessions=sessions, random_state=random.getstate(),
        numpy_state=np.random.get_state(), torch_state=torch.get_rng_state(),
        cuda_states=torch.cuda.get_rng_state_all())
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def train(model, train_records, val_records, cfg, sessions, directory, device):
    directory = Path(directory)
    day_parameters = [p for n, p in model.named_parameters() if n.startswith('day_')]
    other_parameters = [p for n, p in model.named_parameters() if not n.startswith('day_')]
    optimizer = torch.optim.AdamW([dict(params=day_parameters, weight_decay=0),
        dict(params=other_parameters, weight_decay=cfg.weight_decay)], lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler('cuda', init_scale=128.0)
    first_step, best_per, history = 0, float('inf'), []
    resume = directory / 'last_checkpoint.pt'
    if resume.exists():
        old = torch.load(resume, map_location='cpu', weights_only=False)
        if old['config'] != asdict(cfg) or old['sessions'] != sessions:
            raise ValueError('Resume config differs; use a new run directory')
        model.load_state_dict(old['model_state_dict'])
        optimizer.load_state_dict(old['optimizer_state_dict'])
        scaler.load_state_dict(old['scaler_state_dict'])
        first_step, best_per, history = old['step'], old['best_per'], old['history']
        random.setstate(old['random_state'])
        np.random.set_state(old['numpy_state'])
        torch.set_rng_state(old['torch_state'])
        torch.cuda.set_rng_state_all(old['cuda_states'])
        print(f'Resuming at step {first_step}', flush=True)
    loader = DataLoader(Trials(train_records), batch_sampler=DayBatches(train_records, cfg, first_step),
                        collate_fn=collate, num_workers=cfg.workers, pin_memory=True,
                        persistent_workers=cfg.workers > 0)
    start, recent, step = time.perf_counter(), [], first_step
    atomic_json(directory / 'status.json', dict(status='training', step=step, total_steps=cfg.total_steps))
    try:
        for step, batch in enumerate(loader, first_step + 1):
            model.train()
            x, y, lengths, target_lengths, days, _ = batch
            x, y, days = x.to(device), y.to(device), days.to(device)
            cut = random.randrange(cfg.random_cut) if cfg.random_cut else 0
            x, lengths = x[:, cut:], lengths - cut
            x = x + torch.randn_like(x) * cfg.white_noise_std
            x = x + torch.randn(x.shape[0], 1, 512, device=device) * cfg.constant_offset_std
            if step <= cfg.warmup_steps:
                lr = cfg.learning_rate * step / cfg.warmup_steps
            else:
                progress = (step - cfg.warmup_steps) / (cfg.total_steps - cfg.warmup_steps)
                lr = cfg.min_learning_rate + 0.5 * (cfg.learning_rate - cfg.min_learning_rate) * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                logits = model(x, days)
            loss = F.ctc_loss(logits.float().log_softmax(-1).transpose(0, 1), y,
                output_lengths(lengths, cfg), target_lengths, blank=0, reduction='none').mean()
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training loss at step {step}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # GradScaler records overflow during unscale_ and skips that update;
            # it then lowers its scale. Do not turn recoverable AMP overflow into
            # an exception. The separate FP32 preflight checks finite gradients.
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            recent.append(float(loss.detach()))
            if step % cfg.log_every == 0:
                elapsed = time.perf_counter() - start
                record = dict(step=step, train_ctc_loss=float(np.mean(recent)), lr=lr,
                    elapsed_seconds=elapsed, training_peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
                recent.clear()
                history.append(record)
                atomic_json(directory / 'training_history.json', history)
                atomic_json(directory / 'status.json', dict(status='training', **record,
                    total_steps=cfg.total_steps, best_validation_per=None if not math.isfinite(best_per) else best_per))
                print(f'Step {step}/{cfg.total_steps} | loss {record["train_ctc_loss"]:.3f} | '
                      f'{elapsed/60:.1f} min | GPU peak {record["training_peak_gpu_mib"]:.0f} MiB', flush=True)
            if step % cfg.save_every == 0:
                save_checkpoint(resume, model, optimizer, scaler, step, best_per, history, cfg, sessions)
            budget_reached = time.perf_counter() - start >= cfg.max_training_hours * 3600
            if step % cfg.validate_every == 0 or step == cfg.total_steps or budget_reached:
                metrics = evaluate(model, val_records, cfg, device)
                record = dict(step=step, validation_per=metrics['per'], validation=metrics)
                history.append(record)
                print(f'VALIDATION step {step}: PER {metrics["per"]:.2%}', flush=True)
                if metrics['per'] < best_per:
                    best_per = metrics['per']
                    save_checkpoint(directory / 'best_checkpoint.pt', model, optimizer, scaler,
                                    step, best_per, history, cfg, sessions)
                save_checkpoint(resume, model, optimizer, scaler, step, best_per, history, cfg, sessions)
                atomic_json(directory / 'training_history.json', history)
            if budget_reached:
                print('Reached the 3-hour training-session budget; saved a resumable checkpoint.', flush=True)
                break
    finally:
        # A normal interrupt also preserves progress. Abrupt runtime deletion can
        # only recover the last periodic checkpoint.
        save_checkpoint(resume, model, optimizer, scaler, step, best_per, history, cfg, sessions)
    atomic_json(directory / 'status.json', dict(status='training_finished', step=step,
        total_steps=cfg.total_steps, best_validation_per=best_per,
        budget_limited=step < cfg.total_steps))
    return history


def benchmark(model, example, cfg, device, repeats=30):
    model.eval()
    x = example[0][None].to(device)
    day = torch.tensor([example[2]], device=device)
    times = []
    with torch.inference_mode():
        for _ in range(5):
            model(x, day)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            model(x, day)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    return dict(batch_size=1, precision='float32', repeats=repeats,
        input_frames=x.shape[1], signal_seconds=x.shape[1] * 0.02,
        mean_seconds=float(np.mean(times)), median_seconds=float(np.median(times)),
        p95_seconds=float(np.quantile(times, .95)), peak_allocated_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
        parameter_count=sum(p.numel() for p in model.parameters()))


def replay(model, examples, cfg, device):
    model.eval()
    chunks, rates, worst_errors = [], [], []
    with torch.inference_mode():
        # Explicit recorded-data causal replay, not a clinical/live experiment.
        for x, _, day, _ in examples:
            x = x[None].to(device)
            state, outputs, seconds = model.new_stream(), [], 0.0
            for start in range(0, x.shape[1], 4):
                chunk = x[:, start:start + 4]
                torch.cuda.synchronize()
                t = time.perf_counter()
                z = model.stream_chunk(chunk, day, state)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t
                chunks.append(dict(compute_seconds=elapsed, arrival_interval_seconds=chunk.shape[1]*0.02))
                seconds += elapsed
                if z is not None:
                    outputs.append(z)
            full = model(x, torch.tensor([day], device=device))
            streamed = torch.cat(outputs, dim=1)
            error = (streamed - full).abs().max().item()
            torch.testing.assert_close(full, streamed, rtol=5e-4, atol=5e-4)
            worst_errors.append(error)
            rates.append(seconds / (x.shape[1] * .02))
    return dict(mode='cached causal replay of recorded neural signals; no wall-clock sleeping',
        trials=len(examples), chunk_frames=4, nominal_arrival_ms=80,
        mean_compute_to_signal_ratio=float(np.mean(rates)),
        chunk_p95_ms=float(np.quantile([x['compute_seconds']*1000 for x in chunks], .95)),
        deadline_misses=sum(x['compute_seconds'] > x['arrival_interval_seconds'] for x in chunks),
        chunks=len(chunks), full_vs_stream_max_error=max(worst_errors))


def plot_history(history, directory):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    training = [r for r in history if 'train_ctc_loss' in r]
    validation = [r for r in history if 'validation_per' in r]
    axes[0].plot([r['step'] for r in training], [r['train_ctc_loss'] for r in training])
    axes[0].set(xlabel='Training step', ylabel='Mean CTC loss')
    axes[1].plot([r['step'] for r in validation], [100*r['validation_per'] for r in validation], marker='o')
    axes[1].axhline(10.192790877464245, color='gray', linestyle='--', label='Austin released-GRU baseline')
    axes[1].set(xlabel='Training step', ylabel='Validation PER (%)')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(Path(directory) / 'training_curves.png', dpi=160)
    plt.close(fig)


def run(data_dir, baseline_dir, directory, cfg=None):
    cfg = cfg or Config()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('This configured experiment requires a Colab CUDA GPU')
    device = torch.device('cuda')
    baseline_args = yaml.safe_load((Path(baseline_dir) / 'checkpoint/args.yaml').read_text())
    sessions = baseline_args['dataset']['sessions']
    train_records = index_split(data_dir, sessions, 'train')
    val_records = index_split(data_dir, sessions, 'val')
    if len(val_records) != 1426:
        raise ValueError(f'Expected 1426 validation trials, got {len(val_records)}')
    val_ids = sorted([[r['session'], r['block'], r['trial']] for r in val_records])
    val_refs = sorted([[r['session'], r['block'], r['trial'], r['reference_phoneme_ids']] for r in val_records])
    for r in train_records + val_records:
        available = int(output_lengths(r['input_frames'] - (cfg.random_cut - 1), cfg))
        target = r['reference_phoneme_ids']
        needed = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        if available < needed:
            raise ValueError(f'Insufficient CTC output positions for {r["session"]}:{r["trial"]}')
    manifest = dict(training_trials=len(train_records), validation_trials=len(val_records),
        validation_ids_sha256=digest(val_ids), validation_references_sha256=digest(val_refs),
        source_commit=SOURCE_COMMIT, config=asdict(cfg),
        gpu=torch.cuda.get_device_name(0), python=platform.python_version(), torch=torch.__version__,
        dataset='public T15 2025-07-03 release; train/val files; test never read',
        preprocessing='previous-trial normalized public inputs; valid Gaussian std2; '
                      'day-specific Softsign; valid patch14 stride4; output timestamps at right edge',
        receptive_field_output_steps=1 + 2*(cfg.kernel-1)*(2**cfg.blocks-1),
        first_output_available_raw_frame=int(output_end_frames(1, cfg)[0]),
        weights_initialization='TCN and recording-day layers trained from scratch',
        training_ctc='mean unnormalized per-trial CTC losses, blank=0',
        training_precision='float16 AMP with float32 CTC', inference_precision='float32',
        baseline='released pretrained PyTorch GRU; different historical training budget')
    atomic_json(directory / 'run_manifest.json', manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    test_model = TCNDecoder(len(sessions), cfg).to(device)
    checks = dict(causality=verify_causality(test_model, cfg, device),
                  small_batch=smoke_test(test_model, train_records, cfg, device))
    atomic_json(directory / 'preflight_checks.json', checks)
    del test_model
    torch.cuda.empty_cache()
    print('Preflight PASSED: future-input independence, cached replay parity, finite gradients, decreasing loss.', flush=True)
    seed_everything(cfg.seed)
    model = TCNDecoder(len(sessions), cfg).to(device)
    history = train(model, train_records, val_records, cfg, sessions, directory, device)
    best = torch.load(directory / 'best_checkpoint.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(best['model_state_dict'])
    model.eval()
    atomic_json(directory / 'status.json', dict(status='exporting_and_benchmarking', best_step=best['step']))
    tcn_metrics = evaluate(model, val_records, cfg, device, directory, 'tcn')
    torch.save(dict(model_state_dict=model.state_dict(), config=asdict(cfg), sessions=sessions),
               directory / 'tcn_inference_weights.pt')
    sample_dataset = Trials(val_records)
    examples = [sample_dataset[i] for i in [0, len(val_records)//2, len(val_records)-1]]
    tcn_benchmark = benchmark(model, examples[0], cfg, device)
    tcn_replay = replay(model, examples, cfg, device)
    final_causality = verify_causality(model, cfg, device)
    del model
    torch.cuda.empty_cache()
    gru, _ = load_gru(baseline_dir, device)
    gru_metrics = evaluate(gru, val_records, cfg, device, directory, 'gru_colab')
    gru_benchmark = benchmark(gru, examples[0], cfg, device)
    comparison = dict(tcn=dict(validation=tcn_metrics, benchmark=tcn_benchmark,
                                replay=tcn_replay, causality=final_causality, best_step=best['step']),
                      gru=dict(validation=gru_metrics, benchmark=gru_benchmark),
                      fairness=dict(same_validation_trials=True, same_neural_features=True,
                          same_valid_smoothing=True, same_patch_size_and_stride=True,
                          same_inference_device_and_precision=True, same_training_budget=False),
                      limitations=['Released GRU checkpoint versus newly trained TCN; historical training budgets differ.',
                          'Repeated validation-guided selection; these are validation results, not independent test results.',
                          'Latency benchmark uses one fixed trial; replay samples three trials; no clinical claims.',
                          'GRU cached replay timing not yet implemented; TCN replay alone does not establish a streaming speedup.'])
    atomic_json(directory / 'comparison.json', comparison)
    plot_history(history, directory)
    report = (
        f'TCN versus released GRU: official validation partition\n'
        f'Trials: {len(val_records)}; GPU: {torch.cuda.get_device_name(0)}\n'
        f'TCN best training step: {best["step"]} / {cfg.total_steps}\n'
        f'TCN PER: {tcn_metrics["per"]:.4%}\n'
        f'Colab GRU PER: {gru_metrics["per"]:.4%}\n'
        f'Austin saved GRU PER (reference): 10.1928%\n'
        f'TCN parameters: {tcn_benchmark["parameter_count"]:,}\n'
        f'GRU parameters: {gru_benchmark["parameter_count"]:,}\n'
        f'TCN median full-trial latency: {tcn_benchmark["median_seconds"]:.6f} s\n'
        f'GRU median full-trial latency: {gru_benchmark["median_seconds"]:.6f} s\n'
        f'TCN inference GPU peak: {tcn_benchmark["peak_allocated_gpu_mib"]:.1f} MiB\n'
        f'GRU inference GPU peak: {gru_benchmark["peak_allocated_gpu_mib"]:.1f} MiB\n'
        f'TCN cached replay compute/signal ratio: {tcn_replay["mean_compute_to_signal_ratio"]:.4f}\n'
        f'TCN replay chunk p95: {tcn_replay["chunk_p95_ms"]:.3f} ms; nominal interval 80 ms\n\n'
        + '\n'.join(comparison['limitations']) + '\n'
    )
    (directory / 'results_report.txt').write_text(report)
    atomic_json(directory / 'status.json', dict(status='complete', best_step=best['step'],
        tcn_per=tcn_metrics['per'], gru_per=gru_metrics['per']))
    print('COMPLETE: TCN PER', f'{tcn_metrics["per"]:.2%}', '| Colab GRU PER', f'{gru_metrics["per"]:.2%}', flush=True)
    print('Saved files:', [p.name for p in directory.iterdir()], flush=True)
    return comparison
