import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.core.multiarray import scalar
import pandas as pd
import torch
import yaml

parser = argparse.ArgumentParser(description="Export official GRU logits for the full validation set.")
parser.add_argument("--expected-trials", type=int, default=1426)
parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
project = args.project_dir.resolve()
from project_paths import configure_project_environment
configure_project_environment(project)
repo = project / "third_party/nejm-brain-to-text"
sys.path.insert(0, str(repo / 'model_training'))
from evaluate_model_helpers import LOGIT_TO_PHONEME, load_h5py_file, runSingleDecodingStep
from rnn_model import GRUDecoder

from week1_mps_smoke import edit_distance

checkpoint_dir = project / 't15_pretrained_rnn_baseline' / 'checkpoint'
config = yaml.safe_load((checkpoint_dir / 'args.yaml').read_text())
config['use_amp'] = False
model_config = config['model']
sessions = config['dataset']['sessions']
model = GRUDecoder(
    neural_dim=model_config['n_input_features'], n_units=model_config['n_units'],
    n_days=len(sessions), n_classes=config['dataset']['n_classes'],
    rnn_dropout=model_config['rnn_dropout'],
    input_dropout=model_config['input_network']['input_layer_dropout'],
    n_layers=model_config['n_layers'], patch_size=model_config['patch_size'],
    patch_stride=model_config['patch_stride'],
)
allowed = [(scalar, 'numpy.core.multiarray.scalar'), np.dtype,
           type(np.dtype('float64')), type(np.dtype('float32'))]
with torch.serialization.safe_globals(allowed):
    checkpoint = torch.load(checkpoint_dir / 'best_checkpoint', map_location='cpu', weights_only=True)
weights = {
    name.removeprefix('module.').removeprefix('_orig_mod.').removeprefix('module.'): value
    for name, value in checkpoint['model_state_dict'].items()
}
model.load_state_dict(weights, strict=True)
model.eval()
print('Official checkpoint loaded', flush=True)

metadata = pd.read_csv(repo / 'data' / 't15_copyTaskData_description.csv')
torch.set_num_threads(4)
rows, logits_list, offsets = [], [], [0]
total_edits = total_reference = 0
start = perf_counter()
include_session = config['dataset']['dataset_probability_val']
if len(sessions) != len(include_session) or len(set(sessions)) != len(sessions):
    raise ValueError('Invalid checkpoint session configuration.')
validation_sessions = []
for day_index, (session, included) in enumerate(zip(sessions, include_session)):
    if not included:
        continue
    validation_sessions.append(session)
    val_path = project / 'hdf5_data_final' / session / 'data_val.hdf5'
    data = load_h5py_file(val_path, metadata)
    for index, features in enumerate(data['neural_features']):
        features = features[:data['n_time_steps'][index]]
        logits = runSingleDecodingStep(
            torch.as_tensor(features[None], dtype=torch.float32),
            day_index, model, config, torch.device('cpu'),
        )[0]
        assert logits.ndim == 2 and logits.shape[1] == len(LOGIT_TO_PHONEME)
        assert np.isfinite(logits).all()
        raw = logits.argmax(axis=-1)
        keep = np.concatenate(([True], raw[1:] != raw[:-1]))
        prediction = raw[keep & (raw != 0)].tolist()
        reference = data['seq_class_ids'][index][:data['seq_len'][index]].tolist()
        sentence = data['sentence_label'][index]
        if isinstance(sentence, bytes):
            sentence = sentence.decode('utf-8')
        assert isinstance(sentence, str), type(sentence)
        edits = edit_distance(prediction, reference)
        total_edits += edits
        total_reference += len(reference)
        rows.append({
            'session': session, 'block': int(data['block_num'][index]),
            'trial': int(data['trial_num'][index]), 'corpus': str(data['corpus'][index]),
            'reference_text': sentence, 'reference_phoneme_ids': reference,
            'predicted_phoneme_ids': prediction, 'input_frames': len(features),
            'logits_offset': offsets[-1], 'logits_length': len(logits), 'phoneme_edits': edits,
        })
        logits_list.append(logits)
        offsets.append(offsets[-1] + len(logits))
    print(f'{session}: {len(rows)}/{args.expected_trials} validation trials', flush=True)

if len(rows) != args.expected_trials:
    raise ValueError(f'Expected {args.expected_trials} validation trials, found {len(rows)}.')
assert len({(row['session'], row['block'], row['trial']) for row in rows}) == len(rows)
out = project / f"onegram_reranking_{args.expected_trials}"
out.mkdir(parents=True, exist_ok=True)
temporary_logits = out / 'gru_logits.tmp.npz'
np.savez_compressed(temporary_logits, logits=np.concatenate(logits_list),
                    offsets=np.asarray(offsets, dtype=np.int64),
                    phonemes=np.asarray(LOGIT_TO_PHONEME))
summary = {
    'checkpoint': 'Dryad t15_pretrained_rnn_baseline.zip/checkpoint/best_checkpoint',
    'device': 'cpu', 'precision': 'float32', 'sessions': validation_sessions, 'split': 'val',
    'trial_count': len(rows), 'phoneme_edits': total_edits,
    'reference_phonemes': total_reference, 'per': total_edits / total_reference,
    'seconds': round(perf_counter() - start, 2),
    'logit_layout': 'raw PyTorch class order, time rows concatenated, offsets[i]:offsets[i+1] for trial i',
}
temporary_metadata = out / 'validation_trials.tmp'
temporary_metadata.write_text(json.dumps({'summary': summary, 'trials': rows}, indent=2) + '\n')
temporary_logits.replace(out / 'gru_logits.npz')
temporary_metadata.replace(out / 'validation_trials.json')
print(json.dumps(summary, indent=2))
