# R27 simulation code

Use this repository's Week4/Week7 runtime and an existing compatible GPU Python
environment. The current tested environment is Python3.11, PyTorch2.7.1+cu128,
MuJoCo3.8.1, mujoco-warp3.8.1, warp-lang1.13.0 and rsl-rl-lib5.2.
Run commands below from `Progress/Week10`. The local Windows interpreter is
`D:/robotics/SundayA1_mjlab/.venv/Scripts/python.exe`; substitute your own path.

## Status and entry points

- `train.py`: bounded PPO; `--init-from` starts a fresh optimizer when changing
  rewards; `--resume` requires matching reward/noise/training parameters.
- `supervise_recovery.py`: trains100-update segments, evaluates every checkpoint,
  retains the best motion/foot/torso candidate and adjusts weights between rounds.
- `launch_r27_detached.py`: launches an authorized Windows campaign and the
  validated-policy Viser waiter without a visible helper window. JSON launch
  plans in `config/` record this machine's historical paths and need adaptation
  on another machine. Never reuse an existing campaign/run directory.
- `../stop_r27.ps1`: requests a checkpoint and graceful stop. The current
  bounded evaluation may finish before the supervisor stops.
- `../open_training_monitor.bat`: local progress monitor.
- `../open_r27_viser.bat`: Week5/6-style browser/Xbox viewer; requires an accepted
  simulation selection by default. Live unpassed local state blocks fallback to
  an older published policy.

`r27/env_cfg.py` assembles rewards, observations, noise and curricula;
`r27/foot_focus.py` samples startup/right-turn/arm-return rehearsal.
`r27/posture.py` measures actual sagittal root pitch relative to gravity.
`r27/foot_safety.py` measures conservative oriented-box separation, inward toe
yaw, crossing and foot-pair contacts, including physics substeps.

v15's `--denoise-projection foot_tangent_v15` uses `r27/gait_prior.py` to build
a frozen Home Jacobian prior in the root frame. It retains foot lateral
placement/roll/yaw while relaxing the complementary action directions;
`--denoise-nullspace-scale .05` with coefficient0.02 keeps effective0.001 in
those free directions. The actual rank6 matrix, action ordering/scales and
SHA256 are saved in `denoise_projection.json` and bundled for review. This is
a local soft prior; the actor, model, action bounds and hard gates stay fixed.
Recovery feedback uses the latest failed checkpoint and retained seed audits;
the projected mode prevents increasing torso weight during motion/foot failure.

## Acceptance

`evaluate.py` checks20-second forward commands at0.06/0.12m/s.
`check_transitions.py` checks a30-second stop/forward/reverse/left/right sequence.
`check_posture.py --commands stop --seconds 20` adds standing evidence.
The supervisor uses all seven arm poses, four trials per pose, held and moving
arms, nominal conditions and full-noise seeds9742/11742/22742. Extra long/random
audits and14 native MuJoCo cases must pass for the same final checkpoint.

Formal commands require both `--require-foot-safety` and
`--require-trunk-upright`. Default posture diagnostics do not constitute a
release. Motion and survival are checked independently from foot and torso
criteria; a high reward or average passing rate cannot promote a failed trial.
See the contracts in `r27/foot_safety.py` and `r27/posture.py`.

```powershell
python -B -m unittest discover -s code -p 'test_*.py'
```

## Publication

After the supervisor completes every gate, write a reviewed acceptance report,
then run:

```powershell
python -B code/package_candidate.py --name r27_validated_example --report results/Acceptance.md
```

The packager rejects incomplete/failed evidence. It includes the checkpoint,
frozen model/Home, training source snapshot and hashes, matching raw validation
reports, historical teacher and a portable continuation command. Existing
bundles are immutable. `config/published_policy.json` uses repository-relative
paths so a fresh checkout can open the validated viewer.

`deliver_when_ready.py` supports the user's authorized conditional publication.
Its local review manifest fixes the Git parent, branch, remote and source-file
hashes. It waits for this exact campaign to pass, verifies and packages all raw
evidence, confirms Viser readiness, and commits/pushes only the reviewed scope.
Changed files, staged user work, failed gates or non-fast-forward remote changes
stop delivery; it never force-pushes or resets user work. Its machine-specific
manifest and delivery status are ignored local files. This worker is optional;
the training supervisor and Viser waiter do not require Git publication.

Runs, caches, live telemetry, process state and pending selections are local.
Versioned reports distinguish historical failures from accepted evidence.
This workflow validates simulation only.

## v16 output-head experiment

`--actor-update-scope head_only_v16` freezes actor features, empirical
normalization, exploration parameters and ten nonactuating arm-output rows.
Only12 leg output rows train; the checkpoint/inference architecture is unchanged.
`r27/update_scope.py` verifies frozen tensor hashes before every checkpoint;
`actor_update_scope.json` records the effective1548 trainable parameters.
Critic training continues. The portable continuation command includes this flag.

`--reverse-speed-quality-scale 12` adds a bounded positive command-centered
reverse-speed return with0.7s signed-speed EMA,8mm/s scale and1.2s warmup.
It is inactive for forward/stop/turn commands and penalizes both under- and
overspeed. Head continuation keeps learned toe shaping at full strength.
Read-only `check_posture.py --action-diagnostics` reports action/torque saturation
and is always diagnostic-only. `check_upright_feasibility.py` checks nominal
kinematics inside the original bounds; it does not validate dynamics or a policy.

Recovery compares each paired screen with the retained checkpoint. A loss of
strong-noise survival, a lost passing foot gate, or a motion decline beyond
four percentage points (below95percent) counts as a regression even when the
nominal policy passes. Two consecutive regressions restart from the retained
checkpoint at a lower rate. Torso-weight reductions still require nominal gait
regression; noise-related resets do not automatically weaken the torso reward.
When nominal gait and native status match, candidate ranking prioritizes
full-noise survival, zero foot contact/crossing and the20mm gap gate before
strong-noise task completion fractions. Release thresholds stay
unchanged. `config/guarded_head_launch_plan.json` records the earlier v16b
recipe at7e-6 with40percent long-straight rehearsal and its own clean teacher.

## v17 straight-quality and feature adaptation

`config/straight_feature_launch_plan.json` records the first v17 experiment;
`config/three_seed_feature_launch_plan.json` records the v17b continuation.
`--actor-update-scope last_block_v17` trains the last128x128 hidden layer plus
the12 leg head rows (18060 effective parameters). Earlier features, normalizer,
distribution and arm head weights stay frozen and are hash-checked at each
save. The inference state schema remains445/108/22. Arm outputs can change
through the hidden layer, so a0.1-weight clean-teacher arm-history loss accompanies
the leg loss. This scope requires an explicit teacher. Leg imitation fades over
4..10deg total observable tilt, allowing recovery where the source teacher fails.

`--straight-motion-quality-scale 1` enables progress-gated positive path,
heading, two-second mean lateral-velocity and absolute reverse-yaw quality.
It pays no stationary/opposite-direction/turn commands. The reverse yaw average
uses absolute rates so oscillating signs cannot hide yaw jitter. Its v17 training
recipe also reserves about15percent of rows (`env_id%20<3`) for FullLift0.12m/s
straight20..24second holds, distributed across clean/noisy cohorts. Arm state
writes are reset-only; in moving stage these rows retain0.65rad/s target slew.
Other rows keep the existing seven-pose motion and foot-focus sampling.

The formal recipe uses5e-6 fixed rate, teacher coefficient0.02, legacy path
cost scale1.5, full learned toe shaping and the original noise/foot/torso limits.
All full-noise held/moving and native release checks still apply. The Viser
Xbox and browser controls use the tested envelope: forward≤0.12m/s,
reverse≤0.04m/s and turns≤0.12rad/s.

The v17b continuation used torso scale2.0, straight quality1.25 and reverse
speed quality14. `--screen-extra-seeds 11742 22742` adds complete full-noise
screens after every100 updates. All three seeds affect ranking, regression
resets and tuning; a failed extra seed blocks final audits. Passed matching
seed screens are reused as final audit evidence. Reverse yaw/speed failures
can raise the corresponding bounded quality weights in the next round.

## v18 safety-terminal continuation

`config/terminal_safety_launch_plan.json` records v18. The
`--actor-update-scope all_features_v18` scope trains all existing hidden layers
and12 leg head rows (165132 effective parameters), preserving normalizer,
exploration and arm head weights. The445/108/22 inference schema is unchanged.

`--training-safety-scale 1` adds a training-only failed-episode rule: gap<20mm,
any foot contact/crossing, or after1.4s inward>8deg / rearward>6deg /
forward>8deg. The event costs40 after RewardManager dt scaling, and is not a
timeout bootstrap. Initial geometry is checked before learning. Evaluation and
play use the default disabled guard; formal survival/foot/torso gates remain.

`--critic-learning-rate-ratio 20` keeps actor3e-6 while fitting new critic
targets at6e-5. It requires fixed scheduling; groups are configured before
checkpoint load and checked for exact resume. Validators and Viser load only
actor/critic tensors, so optimizer group count does not affect inference.
The clean teacher, confidence mask, FullLift rehearsal, full toe shaping and
three-seed screens remain. Fixed and moving arms plus native checks must all
pass before any release.

## v18b startup and original-failure costs

The v18b plan is `config/startup_all_failure_launch_plan.json`, continuing
from v18's retained `round6_segment1/model_99.pt`. It retains the same actor
update scope and physical limits. The clean teacher is this exact checkpoint
at coefficient0.01; actor/critic rates are4e-6/8e-5, with fixed scheduling.

`--training-safety-profile early_all_failures_v18b` requires a nonzero training
safety scale. It starts the orientation guard at0.2s to address the recorded
FullLift startup failure, and adds the original tilt, height, ground, self and
nonfinite termination flags to the event cost. With safety scale1.5 the event
costs60 once, including overlapping reasons. Reward computation follows all
termination computations and precedes reset. Timeouts/boundaries are excluded.
The default `foot_orientation_v18` retains its original1.4s training warmup.

Formal validators use neither training profile: their existing survival,
foot/torso thresholds and settling windows remain unchanged. Every checkpoint
still screens three full-noise seeds; the same final checkpoint must pass all
held/moving and native checks. See the [v18 review](../results/R27_V18_Review_V18b_20261214.md).

## v18c joint arm rehearsal and paired checkpoint screens

The v18c plan is `config/joint_arm_launch_plan.json`. The opt-in
`--moving-arm-rehearsal-fraction .5` retains held-stage rows while rehearsing
slewed moving-arm requests in a deterministic cohort. Rows0..2 modulo20 remain
held for FullLift stress. Nonreset resampling changes requests only; targets
advance at the existing0.65rad/s. Play and all formal validators keep the
default zero rehearsal fraction. Moving-stage training uses its original mode.

`--screen-both-arms --screen-extra-seeds 11742 22742` evaluates nominal and all
three noisy seeds in both arm modes at every checkpoint. Complementary-arm
failures enter ranking, regression recovery and audit eligibility. Contact and
gap feasibility precede survivor/motion counts in ranking. Final release still
requires the original complete canonical audits and native checks.

Reverse speed and absolute yaw are measured per trial, so simultaneous failures
can increase both corresponding reward families. v18c starts speed quality18
and yaw/action stability2.5 with actor/critic rates3e-6/6e-5. No inference,
model/Home, physical-limit or acceptance changes. See the
[v18b outcome and joint continuation](../results/R27_V18b_Review_V18c_20261214.md).

## V19 projected linear-head updates

The V19 plan is `config/projected_foot_launch_plan.json`.
`--actor-update-scope foot_nullspace_v19` freezes all features, normalization,
exploration and arm outputs. `gait_prior.build` uses the frozen Home model and
actual action scales to identify six foot lateral/roll/yaw directions. Only
the complementary six directions in the existing leg head adapt (774 effective
parameters). Both gradients and actual Adam updates are projected; Adam's
elementwise preconditioner does not preserve a general subspace by itself.

The original head anchor and projection live in `actor_update_scope.json`.
Exact resume verifies its recorded hash and original anchor; save-time checks
verify frozen tensors and the protected delta. Inference uses the same ordinary
linear head, with unchanged state keys/shapes and no projection wrapper.
This is a local first-order Home prior on unclipped actor means, not a physical
foot/clipped-action safety guarantee. All existing acceptance gates remain.

V19 uses actor2e-5/critic6e-5 and no clean-teacher auxiliary, while keeping mixed
arms, early failure cost60 and both-mode three-seed screens every100 updates.
See the [v18c outcome and projected continuation](../results/R27_V18c_Review_V19_20261214.md).

## V19b consistency after the existing action clamp

The V19b plan is `config/clipped_foot_launch_plan.json`. A same-observation
probe confirms that V19's raw-mean projection can leak after action clipping.
The `clipped_foot_v19b` auxiliary instead compares both policies' clipped leg
means, using the identical noisy actor history. The frozen source sees no clean
or privileged input. No extra teacher observation group is allocated.

Use `--actor-update-scope head_only_v16` for the existing frozen-feature leg
head (1548 parameters), coefficient0.05, protected action-delta scale0.01 and
unprotected weight0.01. The complete leg head can compensate clamp nonlinearity;
there is no raw-nullspace hard projection in this profile. Features, normalizer,
exploration and10 nonactuating arm rows remain fixed. The inference network,
action clamp, physical limits and formal gates do not change.

This remains a soft local foot prior, not a physical safety guarantee. Source
projection/teacher hashes and portable continuation flags are packaged by the
existing generic nonuniform-prior support. See the
[V19 outcome and V19b continuation](../results/R27_V19_Review_V19b_20261214.md).

## V20 clipped feature adaptation with raw-arm history consistency

The current plan is `config/clipped_feature_launch_plan.json`. V19b completed
2300 updates/23 paired screens without an acceptable candidate. V20 opens the
last existing nonlinear layer and leg head (18060 parameters), retaining earlier
features, normalizer, exploration and arm head weights. Inference state keys,
shapes and all physical/observation limits remain unchanged.

For clipped-foot feature adaptation, the raw-arm-history loss has weight1 and
compares unbounded student means with unbounded source means on the identical
noisy actor history. This avoids an artificial penalty when identical arm means
both exceed a clamp bound. It regularizes their memory-channel behavior without
claiming exact output-function invariance through trainable features.

Only the leg prior fades with same-noisy observable gravity at4..10deg; the arm
prior stays active. No clean observation group is required. Old clean-teacher
profiles retain their behavior. Actor/critic rates3e-6/6e-5, mixed arms, original
noise and every same-checkpoint release gate remain. See the
[V19b outcome and V20 continuation](../results/R27_V19b_Review_V20_20261215.md).
