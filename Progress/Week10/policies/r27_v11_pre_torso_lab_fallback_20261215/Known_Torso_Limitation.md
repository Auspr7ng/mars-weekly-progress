# R27 torso rearward correction baseline — December12,2026

Recorded 2026-12-12T17:47:19.128817-05:00 (America/Indianapolis). Simulation only.

The user clarified that the issue is rearward torso lean. v11 passes the previous foot/motion audit but has persistent negative sagittal root pitch. v12 now trains an explicit zero-pitch objective and adds independent torso and standing gates. No corrected-policy pass is claimed yet.

Parent checkpoint: `D:\robotics\mars-weekly-progress\Progress\Week10\runs\r27_moving_home_recovery_20261212_01\round4_segment2\model_199.pt`
SHA256: `1dec7da1f252b5adbe3b71a20ec22730b45fdfa9f44ee237a9a771a0222b8ecd`

## Measured Home posture

Positive pitch is forward; negative pitch is rearward. These are worst trial means after1.4seconds settling, from12second constant-command diagnostics with two trials per pose/command.

| Command | Nominal mean pitch deg | Full-noise mean pitch deg |
| --- | ---: | ---: |
| stop | -4.415 | -4.562 |
| forward_slow | -7.905 | -7.791 |
| forward | -6.728 | -6.875 |
| reverse | -9.181 | -9.292 |
| left | -8.135 | -8.916 |
| right | -11.911 | -12.192 |

The full moving-arm parent screen covers20second forward,30second action sequences and20second stop trials across seven poses. Its old motion and foot criteria pass at nominal and strong noise. Its new torso fraction is0 in both screens; worst trial mean rearward lean14.350/14.400deg and peak rearward lean20.560/20.280deg. These parent measurements are not a torso acceptance result.

## Reward change and unchanged physics

- Add continuous sagittal centering cost `(pitch_deg/4)^2`, capped36, weight−1 at the initial scale.
- Add directed rearward cost `relu((-pitch_deg−1)/3)^2`, capped36, weight−2 at the initial scale. Both terms use actual simulated root orientation and target0deg, with no offset subtraction.
- The old upright/sway reward remains. Actor observations stay445, critic108; only12 leg outputs actuate, and10 arm references remain external.
- Keep frozen model/Home,0.24m nominal root height, action ranges, actuator torque/speed limits and0.65rad/s arm slew. Leg coordination is learned by PPO.
- Start from the final v11 checkpoint and refresh the frozen clean-observation teacher to the same checkpoint. Teacher coefficient0.025→0.01 allows the new posture objective to adapt the legs.
- Use512 environments, fixed8e-6 learning rate, unchanged full-noise ranges and25% clean rehearsal. All foot-alignment, gap, collision, switching and focused moving-Home rewards remain active.

## Added hard gates

| Torso measure after settling | Limit |
| --- | ---: |
| Worst trial mean rearward lean | ≤2deg |
| Worst trial mean absolute pitch | ≤3deg |
| Peak rearward lean | ≤6deg |
| Peak forward lean | ≤8deg |

Forward and standing measurements settle for1.4seconds; switching segments settle for1.2seconds. Missing or nonfinite samples fail. A separate20second stop test requires first-episode survival, planar speed≤0.025m/s, absolute yaw≤0.08rad/s and foot clearance≤10mm, together with the new torso and existing foot gates. Forward compensation is limited through absolute-pitch and forward-peak gates.

All old foot gates remain:20mm minimum conservative box separation sampled at20ms, mean inward yaw≤3deg, peak≤8deg, zero foot contact across the10 physics substeps and zero crossing. Nominal/full-noise three-seed, native and same-final-model held/moving-arm audits are required before Viser.

43 tests and12 actual PPO smoke updates pass. At review the full run has17 PPO updates, finite losses and reward version `r27.torso_rearward_correction.v12`. Viser is `waiting_for_validated_policy`, with port8090 listening=False. This verifies training execution, not correction success.

GitHub publication remains paused after the user said to wait and requested the torso fix. No commit or push has been made. Obvious live telemetry/process-state files were added to the local ignore list; final code/results packaging remains pending after the posture work.
