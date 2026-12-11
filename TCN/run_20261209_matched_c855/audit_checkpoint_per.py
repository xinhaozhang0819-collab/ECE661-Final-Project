import hashlib
import json
import random
import sys
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

import h5py
import torch
import yaml

project = Path(__file__).resolve().parents[1]
run_dir = project / 'run_20261209_matched_c855'
local = project.parent
# Use extracted project data, or the notebook's project-local extraction cache.
if not (local / 'hdf5_data_final').is_dir():
    local = local / 'cache/tcn_runtime'
sys.path.insert(0, str(project))
from tcn_experiment import Config, TCNDecoder

torch.set_num_threads(1)
args_path = project.parent / 't15_pretrained_rnn_baseline/checkpoint/args.yaml'
if not args_path.is_file():
    args_path = project.parent / 'cache/tcn_runtime/t15_pretrained_rnn_baseline/checkpoint/args.yaml'
sessions = yaml.safe_load(args_path.read_text())['dataset']['sessions']
ck = torch.load(run_dir / 'best_checkpoint.pt', map_location='cpu', weights_only=False)
step = ck['step']
assert sessions == ck['sessions']
logged = next(r['validation'] for r in reversed(ck['history']) if r['step'] == step and 'validation' in r)
model = TCNDecoder(len(sessions), Config(**ck['config']))
model.load_state_dict(ck['model_state_dict'])
del ck
model.cuda().eval()
print(f'Auditing frozen checkpoint at step {step}', flush=True)

def edits(ref, pred):
    row = list(range(len(pred) + 1))
    for i, token in enumerate(ref, 1):
        nxt = [i]
        for j, other in enumerate(pred, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (token != other)))
        row = nxt
    return row[-1]

@torch.inference_mode()
def audit(split, sample_size=None):
    references = []
    edits_total = truth_total = pred_total = n_empty = 0
    loss_total = 0.0
    with ExitStack() as stack:
        records = []
        for day, session in enumerate(sessions):
            path = local / 'hdf5_data_final' / session / f'data_{split}.hdf5'
            if path.is_file():
                f = stack.enter_context(h5py.File(path, 'r'))
                records.extend((day, f, key) for key in sorted(f.keys()))
        if sample_size:
            records = random.Random(20261209).sample(records, sample_size)
        for i, (day, f, key) in enumerate(records, 1):
            item = f[key]
            ref = item['seq_class_ids'][:int(item.attrs['seq_len'])].tolist()
            assert all(0 < p < 41 for p in ref)
            references.append([sessions[day], int(item.attrs['block_num']), int(item.attrs['trial_num']), ref])
            x = torch.from_numpy(item['input_features'][:]).float().cuda()
            scores = model(x[None], torch.tensor([day], device='cuda'))[0]
            path_ids = scores.argmax(-1).tolist()
            pred = [token for token, _ in groupby(path_ids) if token != 0]
            edits_total += edits(ref, pred)
            truth_total += len(ref)
            pred_total += len(pred)
            n_empty += not pred
            loss_total += torch.nn.functional.ctc_loss(scores.log_softmax(-1)[:, None], torch.tensor(ref, device='cuda'), [len(path_ids)], [len(ref)], blank=0, reduction='sum').item()
            if i % 400 == 0:
                print(split, i, '/', len(records), flush=True)
    digest = hashlib.sha256(json.dumps(sorted(references), separators=(',', ':')).encode()).hexdigest()
    return dict(trials=len(records), edits=edits_total, reference_phonemes=truth_total, predicted_phonemes=pred_total, empty_predictions=n_empty, per=edits_total/truth_total, mean_trial_ctc_loss=loss_total/len(records), reference_sha256=digest)

validation = audit('val')
assert validation['reference_sha256'] == json.loads((run_dir / 'run_manifest.json').read_text())['validation_references_sha256']
print('Independent validation:', validation, flush=True)
training = audit('train', 192)
report = dict(step=step, logged_validation_edits=logged['phoneme_edits'], logged_validation_reference_phonemes=logged['reference_phonemes'], logged_validation_per=logged['per'], validation=validation, training_sample=training, train_sample_seed=20261209, method='One unpadded trial at a time, FP32 eval mode, independent greedy CTC decode and edit distance. Training sample evaluated without augmentation or dropout.')
(run_dir / f'per_audit_step_{step}.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
