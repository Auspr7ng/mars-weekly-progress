# R27 v11 suspended hardware trials, December 16, 2026

The Jetson ran R27 v11 checkpoint 199. The policy controlled 12 leg joints, and the 10 arm joints stayed torque-off while their angles were logged. All three trials received a 0.06 m/s forward request. Readback confirmed that torque was off at all 22 joints after each run. The operator later reported that the feet had touched the ground. The contact frames and loads are unknown. The earlier run therefore cannot serve as a fully suspended baseline. Load bearing, ground speed and forward travel were outside the validated scope.

## Two-second captures for left ankle ID 23

Each of the two frame-by-frame captures in the local `left_ankle_2s.csv` starts at its own first sample. Blank fields indicate missing measurements. The captures came from separate sessions, so the post-stop temperature recovery time is unknown.

| Capture | Duration | Samples | Left ankle ticks | Temperature | Other measurements |
| --- | ---: | ---: | --- | --- | --- |
| After the earlier 50% trial stopped | 2.011 s | 101 | 2111–2113 | Unavailable | Joint positions, IMU and torque-off state only |
| Separate stationary torque-off capture | 2.009 s | 101 | 2085 | Feedback packet 28–29°C, direct register read 28–30°C | Readings differed by at most 1°C. Voltage was 12.2 V. Load, current and status code were all zero. |

The stationary capture is in `~/R27/logs/ankle_idle_baseline_1797439386098745996.jsonl`. Torque readback was off at all 22 joints before and after sampling. The robot remained stationary and torque-off for the capture. The earlier log leaves the time from the left ankle temperature spike to recovery unknown.

## Left ankle ID 23 across trials

Times are relative to the first positive forward velocity command in each trial. The three shutdown events contain error text only. The table uses the time and position from the last complete sample before shutdown. The trigger occurred about one control cycle later. The values are the reported readings, with actual temperature rise undetermined.

| Leg target amplitude | Approximate time after forward command | Left ankle ticks | Temperature reading | Log suffix |
| --- | ---: | ---: | --- | --- |
| 20%, slow | 1.20 s | 2082 | 109°C, shutdown | 1797436203202545735 |
| 50% | 1.35 s | 2050 | 38°C, returned to 29°C one frame later | 1797438051922031865 |
| 100% | 1.15 s | 1871 | Both reads reported 38°C, shutdown | 1797438196627134650 |
| 50% retest | 1.59 s | 2104 | Both reads reported 38°C, shutdown | 1797438919600254081 |

All 5,795 left ankle temperature samples from stationary, torque-off inference and countdown phases fell between 28°C and 30°C. So did all 1,962 samples during Home ramps. The direct register and feedback packet both read the same servo temperature field. The logs leave internal temperature sampling, power and communication faults as possible causes. Investigate the recurring spikes during motion onsite before restarting the motors.

## 50% retest after restoring suspension

The suspension swung during the first countdown, and the program aborted before enabling torque. A second torque-off check collected 400 samples. The left ankle read 28–29°C, load and status code were zero, and the encoder position was stable. The retest enabled torque on the legs only. Both legs moved slowly to R27 Home and held for 25 frames. The maximum position error was 9 ticks, with 0 ticks of variation and 4.99° to 5.22° of forward tilt.

The forward request was 0.06 m/s. The runner completed 101 of 225 frames, about 2.03 s, with a positive forward command for 80 frames. Forward tilt ranged from 4.63° to 5.50°. Relative to the torso, the left and right feet moved through 28.28 and 37.32 mm fore-aft and 4.32 and 6.32 mm vertically. Ground displacement was unmeasured.

On the next read, left ankle ID 23 jumped from 29°C to 38°C. The feedback packet and direct register both reported 38°C, with 12.2 V and status code zero. The reading appears in the shutdown event, outside the normal-frame statistics. The guard stopped the run immediately, and readback confirmed all 22 torques were off. The runner skipped the return to Home. The final maximum leg deviation was 67 ticks. Offline replay reproduced all 101 recorded frames with zero action error. The spike recurred during the suspended retest, leaving the cause of the earlier spike unresolved.

- [50% trial replay up to shutdown](http://127.0.0.1:8091/)
- `~/R27/logs/run_walk_half_legs_1797438860335697477.jsonl` (countdown abort)
- `~/R27/logs/ankle_preflight_1797438905176411866.jsonl` (400-sample check)
- `~/R27/logs/run_walk_half_legs_1797438919600254081.jsonl` (101 frames)

## 20% retest after restoring suspension

After an onsite ankle inspection and restoration of power, the runner collected 300 torque-off samples with full feedback and direct temperature readings. Both read paths reported 29–30°C for left ankle ID 23, with a maximum difference of 1°C. Load and status code were zero. The onsite operator visually confirmed that both feet were off the ground.

Only the lower-body board enabled torque. Both legs moved slowly to R27 Home in 6.54 s. Over the 25-frame hold, the maximum error was 9 ticks, the maximum position variation was 4 ticks, and pitch ranged from +5.49° to +5.91°. The forward trial began after the stability checks passed.

| Measure | Result |
| --- | --- |
| Policy and command | 20% leg amplitude, 0.06 m/s forward request, 225 of 225 frames, 49.75 Hz |
| Fore-aft travel relative to the torso, left / right foot | 10.75 / 11.90 mm |
| Vertical travel relative to the torso, left / right foot | 1.65 / 1.91 mm |
| Pitch during the policy run | 5.39° to 5.98° forward |
| Left ankle dual readings | 880 pairs, feedback packet 28–30°C, direct register 28–31°C, all status codes zero |
| End of run | Maximum leg error of 9 ticks after returning to Home, torque off at all 22 joints, and zero offline replay action error |

The left ankle temperature stayed within the ranges above. The cause of the earlier spike remains unresolved. This retest covered 20% amplitude and suspended motion only. Ground travel remains unverified.

- [Recorded replay of this trial](http://127.0.0.1:8089/)
- `~/R27/logs/ankle_preflight_1797438638763268130.jsonl`
- `~/R27/logs/run_walk_reduced_legs_1797438690473036689.jsonl`

## Results of the three earlier hardware trials

| Leg target amplitude | Policy frames | Left / right fore-aft foot travel | Left / right vertical foot travel | Pitch during policy run | Result |
| --- | --- | --- | --- | --- | --- |
| 20% | 150 / 150 | 11.1 / 12.9 mm | 1.7 / 2.2 mm | +5.07° to +6.84° | Returned to Home |
| 50% | 225 / 225 | 30.4 / 39.3 mm | 5.0 / 6.5 mm | +5.43° to +6.54° | Returned to Home after one anomalous temperature reading |
| 100% | 79 / 225 | 32.9 / 55.1 mm | 8.3 / 3.5 mm | −2.78° to +2.46° | Left ankle temperature spike triggered shutdown |

Positive pitch means forward lean. Foot travel is the peak-to-peak displacement of each sole center relative to the torso, estimated from encoders and model forward kinematics. Initial poses and trial durations varied, and the full-amplitude trial covered only part of the motion. At half amplitude, the left-to-right foot height difference alternated between −6.47 and +4.38 mm. The largest tracking error was at the right ankle in both runs, 44 ticks at half amplitude and 116 at full amplitude. Replay from measured inputs reproduced the raw actions for all three trials with zero maximum absolute error.

## Earlier full-amplitude shutdown

Left ankle ID 23 previously reported 109°C. In the half-amplitude trial, the reading jumped from 29°C to 38°C for one frame, then returned to 29°C. After torque-off, 600 pairs of direct register and feedback packet readings stayed at 29–30°C and differed by at most 1°C. After per-frame dual-read verification was added, both reads in the full-amplitude trial reported 38°C in the same cycle, up from 29°C in the preceding frame, with status code zero and voltage at 12.1 V. The runner stopped immediately. The cause remains unconfirmed, and the reading still needs investigation. This session did not include a ground-walking trial.

The left elbow stopped following its target during one return to Home. Both arms stayed torque-off for the next three runs. The physical zeros for both elbows came from two torque-off recordings with the elbows hanging straight. With torque enabled, each elbow reached approximately 53° against a 57.3° target. Gripper operation remains unverified. The earlier calibration is backed up at `~/R27/calibration/before_elbows_1797437550284904199/`.

## Raw Jetson logs

- `~/R27/logs/run_forward_reduced_legs_1797437863417337950.jsonl`
- `~/R27/logs/run_walk_half_legs_1797438051922031865.jsonl`
- `~/R27/logs/run_walk_legs_1797438196627134650.jsonl`
- `~/R27/logs/telemetry_compare_1797438117558516376.jsonl`

[The half-amplitude hardware replay](http://127.0.0.1:8088/) runs at half speed and supports pausing, scrubbing and orbiting the view. The Jetson serves the replay in read-only mode. Green shows the recorded motor targets and gray shows the measured pose.
