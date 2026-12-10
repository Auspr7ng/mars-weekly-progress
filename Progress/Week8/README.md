# Week 8: Jetson Xbox controller handoff

Prepared for Jaeun Kim on December 4, 2026. This folder separates the Xbox
input reader, the no-motor walking-policy shadow path, and the live hand-motor
controller. The Python files are a snapshot of the versions used on the Sunday
A1 Jetson during the December 3 hand tests. They do **not** implement arm poses
or walking motor control.

![Labeled Xbox controller for left/right hand control](docs/xbox_controller_button_map.png)

The button map uses the controller image from the Week 6 presentation as a
visual reference. LB and RB are the shoulder bumpers on the top edge, so their
arrows point to that edge in the front view. The labels show the **Jetson hand
mapping** below, not the separate MuJoCo simulation mapping.

## Which file is which

| File | Purpose | Motor commands? | Needs |
| --- | --- | --- | --- |
| [`code/jetson_xbox_shadow.py`](code/jetson_xbox_shadow.py) | Finds the paired Xbox Linux input device; `scan` and `monitor` show stick/button input. It also contains the older R25 shadow entry point. | `scan`/`monitor`: no. R25 `shadow`: no motor goals. | Xbox paired to Jetson; readable `/dev/input/event*` device. |
| [`code/jetson_xbox_r26_shadow.py`](code/jetson_xbox_r26_shadow.py) | Sends bounded left-stick commands to R26 **shadow inference** while suspended. It records `xbox_r26_input_*.jsonl`. | **No**. It always calls `r26_rollout.py shadow`. | The Xbox reader above and the existing R26 Jetson runtime, actor, contract, and IMU configuration. |
| [`code/jetson_hand_jog.py`](code/jetson_hand_jog.py) | Shared, read-back-checked servo access and an optional one-motor diagnostic for hand motor ID 6. | Only with `--execute`; normal import does not move a motor. | `rollout.LegBus`, the Feetech SDK, and the hand serial boards. |
| [`code/jetson_xbox_both_hands.py`](code/jetson_xbox_both_hands.py) | Live Xbox control of the **left and right hand fingers only**. `monitor` reads buttons; `run` can move both hand motors. | `run`: **yes**, motor ID 6 on each arm board. | The other Xbox reader, `jetson_hand_jog.py`, and `rollout.LegBus`. |

The hand programs use `LegBus` from the Jetson's existing `rollout.py`, which
imports `v13_math.py`. R26 shadow additionally requires `r26_rollout.py` and
its own runtime files. Those are maintained in the separate
[`sundayA1-Rollout` Jetson repository](https://github.com/Auspr7ng/sundayA1-Rollout/tree/codex/r26-jetson-rollout),
not duplicated here. Place these four Week8 Python files beside the Jetson
runtime files in `~/Sunday_v13_Jetson_Rollout/`. The Feetech SDK is provided by
that runtime's Python environment. [`code/SHA256SUMS`](code/SHA256SUMS) records
the exact handoff file hashes.

## Controller connection and read-only checks

Pair the Xbox controller with the Jetson over Bluetooth; its Xbox light should
stay solid. On the Jetson, from `~/Sunday_v13_Jetson_Rollout/`:

```bash
.venv/bin/python jetson_xbox_shadow.py scan
.venv/bin/python jetson_xbox_shadow.py monitor --seconds 15
.venv/bin/python jetson_xbox_both_hands.py monitor --seconds 15
```

`scan` locates the Xbox device instead of assuming that `event6` is permanent.
The tested controller reported A=304, B=305, Y=308, LB=310, and RB=311.
Confirm those inputs in `monitor` before any motor run. Both monitor commands
read controller state and do not open hand-motor serial ports.

## Live hand controls

With the robot securely suspended, fingers and sweep area clear, and a person
at the **physical motor-power cutoff**, start a bounded bench run:

```bash
.venv/bin/python jetson_xbox_both_hands.py run --seconds 30
```

`--seconds` must be between 1 and 120. At startup release A, Y, and B until
`READY` appears; LB/RB may remain held.

| Hold/select | Action | Result |
| --- | --- | --- |
| LB | A / Y | Open / close the **robot's left** hand. |
| RB | A / Y | Open / close the **robot's right** hand. |
| LB + RB | A / Y | Command both hands in the same direction. If one reaches its endpoint first, the other can finish. |
| Any selection | Press the other A/Y while the first stays held | Stop, wait internally, then follow the **most recently pressed** A/Y. Releasing the newer key stops; the older held key does not resume automatically. |
| Any selection | B | Software stop for both hands. Release A and Y before the next command. |
| Any selection | Release LB/RB, disconnect, timeout, or program exit | Stop the affected hand, or both on a program-level failure, and attempt torque-off readback. |

B is a software stop, **not** the physical motor-power cutoff. If the program
prints `CUT MOTOR POWER NOW` or torque-off cannot be confirmed, use the physical
cutoff. The code never sends arm-pose or leg-motor goals.

The bounded motor settings in this snapshot are:

| Hand | Open tick | Closed tick | Open speed | Close speed |
| --- | ---: | ---: | ---: | ---: |
| Left | 1840 | 2590 | 150 | 150 |
| Right | 1900 | 2650 | 115 | 150 |

Both ranges are 750 encoder ticks; they are **not** a calibrated equality of
finger aperture. The controller limits target lead to 200 ticks, accepts an
endpoint within 50 ticks, caps torque at the motor's previously stored limit
(at most 500), and waits one second internally on direction changes. For a
simultaneous start it enables torque at each hand's current position in stages
before requesting motion.

## Walking and IMU status for this weekend

The current Jetson uses an **LSM6DSV16X**, not the old R25 BNO055. The R25
`shadow` mode in `jetson_xbox_shadow.py` is historical; use its `scan` and
`monitor` modes for connection checks. The R26 wrapper is a **no-motor** check:

```bash
.venv/bin/python jetson_xbox_r26_shadow.py --seconds 5 --suspended-fixed-base
```

It requires the existing R26 runtime and a supported, near-upright suspended
robot. The deployed R26 runner expects the IMU on bus 7 at address `0x6B`.
The IMU mounting transform, calibration, body-velocity observation, and
walking motor-output readiness still require separate verification. The
R26 wrapper does not authorize a walking `run`. Start with the
[`r26_imu.example.json` reference](https://github.com/Auspr7ng/sundayA1-Rollout/blob/codex/r26-jetson-rollout/r26_imu.example.json)
and the runtime's `r26_rollout.py` checks before any motor-output plan.

### Separate R26 motor-code handoff for Jaeun

The [experimental R26 Jetson branch](https://github.com/Auspr7ng/sundayA1-Rollout/tree/codex/r26-jetson-rollout)
is also relevant to a policy/IMU review. It is a separate repository and is
**not** one of the four Xbox hand-control files above:

| File | What Jaeun should inspect |
| --- | --- |
| [`r26_rollout.py`](https://github.com/Auspr7ng/sundayA1-Rollout/blob/codex/r26-jetson-rollout/r26_rollout.py) | R26 observation construction, IMU adapter, policy inference, `shadow` mode, and the explicitly gated `run` mode that can command 22 motors. |
| [`r26_home.py`](https://github.com/Auspr7ng/sundayA1-Rollout/blob/codex/r26-jetson-rollout/r26_home.py) | Supervised, slow return to the captured Home pose. |
| [`r26_servo_audit.py`](https://github.com/Auspr7ng/sundayA1-Rollout/blob/codex/r26-jetson-rollout/r26_servo_audit.py) | Read-only check of the servos' stored limits; added after the motor tests and not yet run on the robot. |
| [`docs/R26_JETSON.md`](https://github.com/Auspr7ng/sundayA1-Rollout/blob/codex/r26-jetson-rollout/docs/R26_JETSON.md) | Full setup assumptions, test history, log names, and open issues. |

This code **did command motors** during short tests with the robot suspended:
two seconds at `stop`, two and six seconds at `forward 0.06 m/s`. Those tests
completed; they do not establish ground walking. A `forward 0.20 m/s` retry
stopped around 4.5 seconds after the right knee's goal-to-encoder lag exceeded
the 220-tick guard (about 229 ticks in the log). The later optional
`--adaptive-tracking` change and servo audit passed offline checks but have
**not** been uploaded to Jetson or tested on the motors. The robot-specific
`r26_imu.json` is deliberately untracked; the published example is not a
verified replacement. For Jaeun, share this branch as the experimental
starting point and the linked test history, rather than describing it as a
validated walking controller.

## What was verified and what remains open

- The Xbox paired wirelessly to the Jetson and the button codes above were
  read from the actual device.
- Left and right hand opening/closing, a held-button A-to-Y reversal, and
  two-hand motion were observed on the suspended robot. The operator confirmed
  physical finger movement. Opening speed 115 on the right was selected after
  150 felt too fast and 75 too slow; visual speed matching should be checked
  again.
- Intermittent servo communication/readback errors (`-6`/`-7`) occurred in
  earlier runs. One left torque-off readback failed once and succeeded on
  retry. This is not a long-duration reliability certification.
- No walking motor-output test is established by these four Xbox files. IMU
  calibration and any prior right-elbow/mechanical concern should be checked
  independently.

The labeled controller map shows the live **hand** controls. The R26
walking-policy shadow path is separate and has no motor output.

## December 10 report

The [two-week presentation with embedded arm and rollout videos](../Week9/progress/README.md)
records the later simulation-to-real comparison and supervised hardware tests.
Its training proposal is not a validated or deployed policy.
