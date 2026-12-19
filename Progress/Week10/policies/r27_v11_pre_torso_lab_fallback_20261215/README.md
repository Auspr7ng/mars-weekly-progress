# R27 v11 laboratory fallback before torso-angle training

This bundle contains the requested earlier version, `r27.moving_home_turn_rehearsal.v11`, from `model_199.pt`.
Forward and reverse walking, left and right turns, transitions, foot clearance and collision checks passed the original full simulation evaluation.
**This checkpoint predates the torso-angle reward, still leans backward and falls short of the later torso criteria.**
The lab can use this bundle independently of V20 training, automated validation and model selection.

## Get the model from main

Use the default branch, `main`, and keep the repository's `Progress/Week4`, `Week6`, `Week7` and `Week10` directories.

```bash
git clone https://github.com/Auspr7ng/mars-weekly-progress.git
cd mars-weekly-progress/Progress/Week10
python policies/r27_v11_pre_torso_lab_fallback_20261215/infer.py --self-test
python policies/r27_v11_pre_torso_lab_fallback_20261215/verify_package.py
```

CPU inference requires only NumPy. The exports include observation normalization.

| File | Purpose |
| --- | --- |
| `policy.pt` | TorchScript export. Load with `torch.jit.load(..., map_location="cpu").eval()` and pass a float32 array of shape `[batch,445]`. |
| `policy.onnx` | ONNX opset 17 export with a dynamic batch dimension, `observation` input and `raw_action` output. |
| `actor.npz`, `infer.py` | NumPy inference for integration with existing experiment runners. |
| `model_199.pt` | Original RSL-RL training checkpoint. |
| `actor_contract.json`, `inference_contract.json` | Layout of the 445 inputs, order of the 22 joints, normalization and action conventions. |
| `action_contract.json` | Original joint Home angles, residual scales, filtering, speed limits and position limits. |
| `observation_reference.py` | Hardware-independent reference for scaling a single frame and building the five-frame history. |
| `dynamics/` | Original training model and Home pose. |
| `training_source.zip`, `run.json` | Original training snapshot and reward configuration, with hashes verified for 77 source files. |
| `validation/`, `validation_summary.json` | Complete original validation records for this checkpoint. |
| `SHA256SUMS.txt` | Package integrity checksums. |

The input groups five frames by observation term. Within each term, order samples from oldest to newest. On reset, fill the history with copies of the first frame.
**The actor takes 445 inputs and produces 22 raw outputs. The 12 leg outputs in columns 10–21 control the legs.**
Clip all 22 outputs to `[-1,1]` and use the full clipped vector for the `last_action` history. A separate 10-value arm reference supplies the arm targets.
Joint positions are offsets from the stored Home angles in radians. Multiply body-frame gyro readings in rad/s by 0.25 and joint velocities by 0.05. See the contracts for the remaining conventions.
Use measured state for state inputs and preserve the term-major history layout.

## Viser and Xbox simulation

From `Progress/Week10`, use the Python 3.11 and CUDA environment already set up for Week 4. See the [Week 4 requirements](../../../Week4/code/requirements.txt) and [Week 6 requirements](../../../Week6/code/requirements.txt).

```bash
python policies/r27_v11_pre_torso_lab_fallback_20261215/start_simulation.py --port 8090
```

On Windows, set `WEEK10_PYTHON` to `python.exe` in the existing environment and run `open_v11_fallback.bat`.
Open `http://127.0.0.1:8090/` and select Xbox or Browser panel. The browser panel offers seven arm poses, forward and reverse commands, and turns.
To enable Xbox input, center both sticks and release the buttons at startup. Use the left stick for locomotion, the right stick for the arms and B to stop.
The launcher previews this bundle's checkpoint independently of the active training selection.

## Original validation and known limitations

The original evaluation used three high-noise seeds (9742, 11742 and 22742), seven poses, held and moving arms, and four starts per pose.

- All 336 twenty-second forward trials, 168 reverse trials and 1,512 transition segments passed.
- The minimum foot gap was 21.158 mm against a 20 mm minimum. The worst mean toe-in was 2.880°, with a peak of 4.783°. There were zero foot-to-foot contacts or crossings.
- The largest lateral drift in the 20-second forward trials was 146.772 mm against a 150 mm limit. All 14 independent native MuJoCo checks passed.
- The original JSON files also contain the long-duration, randomized-start and noise-free checks.

These results come from archived rollouts verified against the same model hash.
The 20-second standing and torso-angle criteria were added later. Follow-up diagnostics measured peak rearward lean of about 20.56° with moving arms. See the [torso limitation report](Known_Torso_Limitation.md).
The bundle provides the simulation model, inference interface and simulation launcher. Hardware calibration and motor-runner validation are separate.
