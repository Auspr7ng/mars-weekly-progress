"""Gather retained actor weights/normalizer and verify conditional parity."""
import torch
from tensordict import TensorDict
from .interface import migration_columns

def migrate_actor(source, indices):
    result = {k: v.clone() for k,v in source.items()}
    for k in ("obs_normalizer._mean", "obs_normalizer._std", "obs_normalizer._var"):
        result[k] = result[k][..., indices].clone()
    result["mlp.0.weight"] = result["mlp.0.weight"][:, indices].clone()
    return result

def transfer(runner, path, old_joint_names, retained, actor_bundle=None):
    saved = torch.load(path, map_location=runner.device, weights_only=False)
    old = saved["actor_state_dict"]
    if actor_bundle is not None:
        import json,hashlib
        from pathlib import Path
        import numpy as np
        folder=Path(actor_bundle)
        info=json.loads((folder/"actor_contract.json").read_text())
        if hashlib.sha256((folder/"actor.npz").read_bytes()).hexdigest()!=info["actor_npz_sha256"] or info["observation_dim"]!=510:
            raise ValueError("Robust actor bundle hash/schema mismatch")
        spec=json.loads((path.parent/"run.json").read_text())
        if any(info[k]!=spec[k] for k in ("model_sha256","nominal_sha256")):
            raise ValueError("Robust actor model/Home mismatch")
        with np.load(folder/"actor.npz",allow_pickle=False) as arrays:
            for k in old:
                exported=k.replace(".","_")
                if exported in arrays:
                    old[k]=torch.as_tensor(arrays[exported],device=runner.device).clone()
    if old["mlp.0.weight"].shape[1] != 510:
        raise ValueError("Expected the selected 510-input R26 parent")
    indices = migration_columns(old_joint_names, retained)
    runner.alg.actor.load_state_dict(migrate_actor(old, indices))
    runner.alg.critic.load_state_dict(saved["critic_state_dict"])
    runner.alg.actor.eval()
    generator = torch.Generator(device=runner.device).manual_seed(2747001)
    probe = old["obs_normalizer._mean"].expand(64, -1).clone()
    probe[:, indices] += old["obs_normalizer._std"][:, indices] * torch.randn(64, 445, device=runner.device, generator=generator)
    x = (probe - old["obs_normalizer._mean"]) / (old["obs_normalizer._std"] + .01)
    with torch.inference_mode():
        for layer in (0,2,4,6):
            x = x @ old[f"mlp.{layer}.weight"].T + old[f"mlp.{layer}.bias"]
            if layer != 6:
                x = torch.nn.functional.elu(x)
        actual = runner.alg.actor(TensorDict({"actor": probe[:, indices]}, batch_size=[64]))
    error = float((x - actual).abs().max())
    if error > 5e-5:
        raise AssertionError(f"Input migration parity failed: {error}")
    # Allow adaptation; copied normalizer counts must not freeze the new data.
    for network in (runner.alg.actor, runner.alg.critic):
        network.obs_normalizer.count.clamp_(max=200_000)
    with torch.no_grad():
        runner.alg.actor.distribution.std_param.clamp_(min=.05, max=.07)
    runner.alg.train_mode()
    return dict(source=str(path), actor_bundle=str(actor_bundle) if actor_bundle else None,
                critic_source=str(path), retained_columns=indices, max_abs_difference=error,
                parity_scope="Conditional equivalence with removed channels fixed at source normalizer mean; not gait equivalence",
                optimizer_reset=True, actor_inputs=445, critic_inputs=108)
