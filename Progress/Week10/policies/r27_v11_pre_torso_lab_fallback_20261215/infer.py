"""Portable deterministic R27 v11 inference; NumPy only, no motor access."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


class NumpyActor:
    def __init__(self, folder=HERE):
        folder = Path(folder)
        contract = json.loads((folder / 'inference_contract.json').read_text())
        path = folder / 'actor.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest() != contract['actor_npz_sha256']:
            raise ValueError('Actor checksum mismatch')
        with np.load(path, allow_pickle=False) as data:
            self.params = {k: data[k].copy() for k in data.files}
        for i, shape in [(0, (256, 445)), (2, (128, 256)), (4, (128, 128)), (6, (22, 128))]:
            if self.params[f'mlp_{i}_weight'].shape != shape:
                raise ValueError('Unexpected actor architecture')

    def __call__(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        if x.ndim not in (1, 2) or x.shape[-1] != 445 or not np.isfinite(x).all():
            raise ValueError('Expected finite [445] or [batch,445] float observations')
        x = (x - self.params['obs_normalizer__mean']) / (self.params['obs_normalizer__std'] + .01)
        for i in (0, 2, 4, 6):
            x = x @ self.params[f'mlp_{i}_weight'].T + self.params[f'mlp_{i}_bias']
            if i != 6:
                negative = x < 0
                x[negative] = np.expm1(x[negative])
        if not np.isfinite(x).all():
            raise FloatingPointError('Nonfinite raw action')
        return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--observation', type=Path, help='445-column .npy file')
    p.add_argument('--output', type=Path, help='Output .npy file;22 raw outputs, not motor goals')
    args = p.parse_args()
    actor = NumpyActor()
    if args.self_test:
        with np.load(HERE / 'inference_fixture.npz', allow_pickle=False) as fixture:
            error = float(np.max(np.abs(actor(fixture['observations']) - fixture['raw_actions'])))
        if error > 2e-5:
            raise AssertionError(f'Inference parity failed: {error}')
        print(f'R27_V11_INFERENCE_OK max_abs_error={error:.9g}')
    elif args.observation and args.output:
        np.save(args.output, actor(np.load(args.observation, allow_pickle=False)))
    else:
        p.error('Use --self-test or both --observation and --output')


if __name__ == '__main__':
    main()
