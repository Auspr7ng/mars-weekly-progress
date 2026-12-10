# Week 10 training plan — R26 sim-to-real

**Prepared:** December 10, 2026

**Goal:** train a walking policy that uses only observations available on the
current Sunday A1, accepts Xbox walking commands and right-stick arm-pose
requests, and passes independent simulation checks before a supervised Jetson
trial. Windows GPU or Gilbreth is the compute host; neither host changes the
robot's sensor contract.

## 1. Starting evidence and decision

- [Week 7 Round 4 checkpoint 600](../Week7/README.md) is the selected **simulation**
  candidate. Its [actor contract](../Week7/policies/r26_round4_checkpoint600/actor_contract.json)
  is 510 inputs, five history frames, 22 raw outputs at 50 Hz. Only 12 leg
  outputs are applied; 10 arm targets come from held references. It is not a
  hardware release. Held poses were tested; moving arms during an episode were
  not.
- The [Week 9 report](../Week9/README.md) records a forward Xbox command on the
  suspended robot without demonstrated travel. The rollout supplied **zero**
  where the policy expected simulated body linear velocity. A joystick command
  is desired speed, not measured speed. This interface mismatch is a concrete
  hypothesis for failure; it does not prove a sole cause. Servo lag, Home/IMU
  calibration, timing, and contact dynamics also need checking.
- Reuse the Week 7 model, limits, reward definitions and evaluation tools as
  the controlled baseline. Do **not** call the old `--round 4` script a Week 10
  run: it still builds the 510-input actor and fixed-in-episode arm references.

## 2. Freeze the real interface before PPO

The new actor proposal is **5 × 89 = 445** inputs. Keep the existing **term-major
history ordering** and write a new schema/contract; do not silently relabel an
old 510-input checkpoint. Per frame:

| Term | Size | Simulation actor value | Jetson source and parity check |
| --- | ---: | --- | --- |
| Body angular rate | 3 | Gyro-like body-frame rate with measured bias/noise/delay | LSM6DSV16X gyro, transformed sensor → body; verify axis signs and rad/s while manually rotating the suspended torso. |
| Projected gravity | 3 | Fused/gravity body vector with matching filter/delay | Existing IMU gravity/orientation estimate; check upright and known tilts after the new Home calibration. |
| Walking command | 3 | Same filtered `vx, vy, yaw-rate` command pipeline | Xbox **left** stick; `vy=0` if no strafe. Log raw stick, deadzone, filtered value, units and timeout behavior. |
| Joint position offset | 22 | Servo-observable joints in the **exact motor/actor order** | 22 encoders converted using captured Home ticks, signs and scale; compare each joint's zero and direction. |
| Joint velocity | 22 | Finite-difference/filtered encoder-like velocity | Same 22 encoders and timebase; document filter, clamping and startup history. |
| Previous raw action | 22 | Previous policy output before arm override | Software state in the Jetson runner; keep the existing 22-output convention for migration/parity, while only 12 leg outputs actuate. |
| Gait phase | 2 | Same sin/cos cadence and gate implementation | Software oscillator, reset and stop behavior identical to simulation. |
| Heading error | 2 | Same *relative* yaw-error sin/cos using drift-aware reset | IMU-integrated relative yaw; compare sign, reference reset and drift over the intended short run. No absolute heading claim. |
| Arm reference offset | 10 | Current bounded arm targets relative to Home | Xbox **right** stick → height/spread target generator → ten joint references. Log reference and measured arm q separately. |

Remove from the **actor** the three true body linear-velocity values and five
unobserved head/finger joints' positions **and** velocities (13 values/frame,
65 total). Simulation may still use true velocity, contacts and foot height
for **critic/reward/evaluation only**; document that separate critic schema.
The hands remain independent A/Y + LB/RB control, outside the walking actor.
Do not infer body translation by integrating raw accelerometer samples for this
first policy.

**Required artifact before training:** a versioned `actor_contract.json` plus
a term-by-term parity report built from a short real log and a synthetic/native
simulation replay. Assert shape, order, scale, coordinate frame, Home offsets,
history initialization, sample timing and finite values. A 445-dimensional
tensor alone does not establish parity. Record the IMU mounting transform,
gyro bias, Home ticks, servo signs, Xbox map and 50 Hz timing in the private
run manifest; keep robot-specific calibration and raw logs out of Git.

## 3. Implementation sequence

1. **P0 — real-log audit.** Obtain the already recorded Jetson logs (IMU,
   encoder position/velocity, Xbox commands, policy actions, targets, actual
   joint tracking, loop timestamps). Confirm the post-repair Home and the
   left/right joint mapping. Identify missing fields rather than fabricating
   them. Quantify per-joint lag/stall, IMU offset/drift, command delay and
   dropped cycles. Record which parameters are measured and which remain
   assumptions. No new physical sensor is required.
2. **P1 — interface code and tests.** Create a Week 10 observation builder
   used by simulation and a reference Jetson log replay. Remove the 13
   unavailable per-frame channels, retain term-major five-frame history,
   version normalization/action export, and check 445/critic dimensions at
   startup. Keep 12 leg outputs and external 10 arm targets. Map the right
   stick to bounded height/spread references through **one shared function**;
   use the existing stop/deadzone/slew semantics and soft limits. Include
   Home, held and moving stick requests in tests; use explicit ten-joint
   reference schedules for asymmetric robustness tests, since the two-axis
   stick map alone does not specify independent left/right arm motion. Separate the
   physical hand-open/close commands from these arm references.
3. **P2 — dynamics and observation model.** Match measured encoder
   quantization, velocity filtering, sample/actuation delay and servo
   speed/torque/target tracking. Randomize uncertain mass/inertia, friction,
   motor gain, delay, IMU bias/noise and small Home/pose offsets within
   **measured or justified** ranges. Report the nominal case and randomized
   holdouts separately. Do not compensate by increasing physical motor limits
   or changing the verified Home. If log evidence is too thin, run a modest
   conservative range and label it provisional.
4. **P3 — staged training.** First reproduce the held-arm Home/fixed-pose
   baseline with the 445-input actor. Then train stand, low-speed forward and
   turns with right-stick arm-reference changes; add higher commands only
   after these pass. Include both symmetric and asymmetric poses, command
   transitions, neutral-stick stop, and controller disconnect. Use true
   simulation speed/contact only in rewards and critic. Warm-start by
   explicitly remapping the old first-layer weights/normalizer to retained
   channels and verifying the mapping; otherwise train a fresh model and
   compare. The existing `--init-from` is not shape-compatible by itself.
5. **P4 — independent selection.** Compare the new checkpoint with Week 7
   Round 4 checkpoint 600 under matched commands, seeds, duration and arm
   schedules where the interfaces allow. Test both fixed and random start
   phases, native MuJoCo, stop/restart, reverse, both turns, held and moving
   arms, randomized dynamics and latency. Publish metrics and videos for
   **actual** forward displacement, both feet's swing, falls, heading,
   joint tracking and arm-reference tracking. Reject any candidate that merely
   survives or twists in place. Keep a distinct real-observable evaluation
   path that never feeds ground-truth velocity to the actor.
6. **P5 — package for review.** Save source hashes, model/Home hashes, seed,
   dependency versions, full observation/action contract, normalization,
   deterministic export/parity, evaluation tables and a short failure review.
   Only a candidate that passes P0–P4 advances to suspended Jetson **shadow**
   comparison. Motor-output tests are a separate supervised decision.

## 4. Stop/go checks

| Gate | Required evidence to continue |
| --- | --- |
| Before any long PPO run | 445-input simulation and log-replay observations agree term by term in order/units; right-stick mapping and Home/IMU transform are documented; existing motor limits remain intact. |
| After a short smoke run | No NaN, dimension mismatch or obvious stationary/twisting exploit; loss and checkpoint writing work; stopped arms and legs respect targets/limits. |
| Candidate selection | Matched 6/12/20 s matrices plus native and transition checks; report both-foot lift and net forward displacement. Target the Week 7 walking gate (speed ≥80% of command, ≥2 swings/foot, mean swing peak ≥20 mm each, drift <0.15 m) **and** no regression against the selected R26 candidate. These are simulation gates, not proof of real walking. |
| Before any motor command | Shadow observations/actions agree with offline replay; real IMU, encoder, controller and timing logs are finite and correctly ordered; servo lag and Home checked. A human then reviews a bounded, suspended test plan. |

If a gate fails, fix the contract or model and rerun the **same** held-out
evaluation. Do not tune the acceptance threshold to a failed checkpoint.

## 5. Windows or Gilbreth execution

**Shared:** work from this Git repository with Week 4 and Week 7 kept as
sibling folders. Preserve the selected Week 7 checkpoint and frozen model.
Use a compatible Python 3.11, CUDA, MuJoCo, Warp, Torch and RL environment;
record exact versions and hashes in the new run. Keep `runs/`, caches and raw
Jetson logs outside commits. The [Week 7 code guide](../Week7/code/README.md)
and [training code](../Week7/code/train.py) are references, not a ready-made
Week 10 launcher.

| Host | Preparation and run policy |
| --- | --- |
| Home Windows PC | Clone/pull this branch; point a new `WEEK10_PYTHON` or equivalent variable at the compatible venv. Run interface unit/parity checks, then an environment check and a small PPO smoke run. Use a unique Week10 run directory and local monitor. Do not launch `start_round4.bat` as the new policy. |
| Gilbreth with Codex | Give Codex this plan and repo/branch, plus access to the **approved compute allocation** and the needed private logs/calibration through the site's normal secure route. Have it inspect scheduler/GPU/conda/module rules on Gilbreth, implement and test the same contract, then submit a bounded job with checkpointing. Do not assume a queue, GPU type, module name or absolute path until verified there. |

Both paths should produce the **same versioned source and evaluation format**;
the host is a compute choice, not a separate policy design. Prefer the host
where the compatible dependencies and GPU run first. A long run starts only
after the P0/P1 gate and short smoke run succeed.

### Copy/paste brief for Codex on either host

> Implement Week10 from `Progress/Week10/Training_Plan.md` on a new
> `codex/week10-...` branch. Start by reading the Week7 selected R26 contract,
> frozen model and the available Jetson logs. Implement a versioned 445-input,
> five-history-frame actor using only IMU angular rate/gravity/relative yaw,
> 22 encoder q/dq, Xbox left-stick walking command, software action/phase and
> right-stick 10-joint arm references. Preserve term-major ordering, 50 Hz,
> 22 raw outputs with only 12 applied leg outputs, and external arm targets.
> Do not copy the old 510-input runner unchanged. First deliver term-by-term
> sim/log replay parity tests and a short GPU smoke run. Measure and document
> actual timing/servo/IMU uncertainty before adding bounded randomization.
> Train held poses first, then moving arms, and evaluate matched 6/12/20 s,
> native, transition and randomized cases. Package a candidate only with
> source hashes, contract, export parity, metrics, videos and known failures.
> Keep private calibration/logs and all unselected runs out of Git. Do not
> command robot motors as part of this compute task.

## 6. Result to write back into Week 10

Add a concise run review with: commit/hash and host; exact actor/critic/action
contract; calibration and uncertainty source (without private raw data);
training schedule and checkpoint; matched baseline/candidate tables; video;
pass/fail for every gate; and the next single bottleneck. Until then, this
document is a design and handoff, not a reported experimental result.
