"""Reproduce portable NumPy, TorchScript and ONNX exports from the original v11."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


class TensorActor(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.register_buffer('mean', state['obs_normalizer._mean'].clone())
        self.register_buffer('std', state['obs_normalizer._std'].clone())
        self.mlp = nn.Sequential(nn.Linear(445, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 22))
        self.mlp.load_state_dict({k.removeprefix('mlp.'): v for k, v in state.items() if k.startswith('mlp.')}, strict=True)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.mlp((observation - self.mean) / (self.std + .01))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2)
    checkpoint = HERE / 'model_199.pt'
    if sha(checkpoint) != '1dec7da1f252b5adbe3b71a20ec22730b45fdfa9f44ee237a9a771a0222b8ecd':
        raise ValueError('Unexpected original checkpoint')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['actor_state_dict']
    actor = TensorActor(state).eval()
    torch.jit.script(actor).save(str(HERE / 'policy.pt'))
    torch.onnx.export(actor, (torch.zeros(1, 445),), str(HERE / 'policy.onnx'), input_names=['observation'], output_names=['raw_action'], dynamic_axes={'observation': {0: 'batch'}, 'raw_action': {0: 'batch'}}, opset_version=17, dynamo=False)
    params = {k.replace('.', '_'): v.detach().numpy() for k, v in state.items() if k.startswith(('obs_normalizer.', 'mlp.'))}
    np.savez(HERE / 'actor.npz', **params)
    contract = json.loads((HERE / 'actor_contract.json').read_text())
    contract.update(source_checkpoint_sha256=sha(checkpoint), actor_npz_sha256=sha(HERE / 'actor.npz'), torchscript_sha256=sha(HERE / 'policy.pt'), onnx_sha256=sha(HERE / 'policy.onnx'),
                    normalization_included=True, normalization='(observation-mean)/(std+0.01)', dtype='float32', input_shape=['batch', 445], output_shape=['batch', 22],
                    tensor_input_name='observation', tensor_output_name='raw_action',
                    action_note='Clip all22 outputs to[-1,1]; retain all22 clipped outputs in last_action history. Only columns10:22 drive legs through the archived filtering, slew and limits. Ten arm targets come from the external reference.',
                    legacy_fallback=True, explicit_torso_angle_reward=False, new_torso_gates_passed=False)
    (HERE / 'inference_contract.json').write_text(json.dumps(contract, indent=2) + '\n', encoding='utf-8', newline='\n')
    from infer import NumpyActor
    from tensordict import TensorDict
    from rsl_rl.models import MLPModel
    official = MLPModel(TensorDict({'actor': torch.zeros(1, 445)}, batch_size=[1]), {'actor': ['actor']}, 'actor', 22, hidden_dims=(256, 128, 128), activation='elu', obs_normalization=True).eval()
    official.load_state_dict({k: v for k, v in state.items() if not k.startswith('distribution.')}, strict=True)
    rng = np.random.default_rng(154742)
    samples = (params['obs_normalizer__mean'] + params['obs_normalizer__std'] * rng.normal(size=(256, 445))).astype(np.float32)
    samples = np.concatenate([samples, np.zeros((1, 445), dtype=np.float32)])
    x = torch.from_numpy(samples)
    with torch.inference_mode():
        expected = official(TensorDict({'actor': x}, batch_size=[len(x)])).numpy()
        jit_result = torch.jit.load(str(HERE / 'policy.pt')).eval()(x).numpy()
    import onnx
    from onnx.reference import ReferenceEvaluator
    graph = onnx.load(str(HERE / 'policy.onnx'))
    onnx.checker.check_model(graph)
    onnx_result = ReferenceEvaluator(graph).run(None, {'observation': samples})[0]
    errors = dict(numpy=float(np.max(np.abs(NumpyActor()(samples) - expected))), torchscript=float(np.max(np.abs(jit_result - expected))), onnx_reference=float(np.max(np.abs(onnx_result - expected))))
    assert max(errors.values()) < 2e-5, errors
    np.savez(HERE / 'inference_fixture.npz', observations=samples[:8], raw_actions=expected[:8])
    report = dict(passed=True, probes=len(samples), max_abs_errors_vs_official_rsl_actor=errors, tolerance=2e-5, normalization_included=True, scope='Numerical inference parity; original motion/foot rollouts are separate evidence')
    (HERE / 'export_parity.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('V11_PORTABLE_EXPORTS_OK', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
