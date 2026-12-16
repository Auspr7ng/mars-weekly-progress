# MARS weekly progress

Weekly research notes, code, slides, and visual evidence for the Sunday A1 / FlexiTac work in Isaac Sim and mjlab.

Weeks 1 and 2 depend on local robot assets and an Isaac Sim environment. Week 3 includes the Sunday A1 model resources and a portable mjlab demo. Use an existing compatible mjlab environment and an NVIDIA GPU, then open `Progress/Week3/start_demo.bat` on Windows. See the [Week 3 README](Progress/Week3/README.md) for requirements and Linux commands.

Week 4 adds whole-body RL walking, speed/stop/reverse/turn control, a body-relative spring joystick, and the original eight distance heatmaps. Its English release includes the accepted checkpoint, frozen framework/viewer sources, model assets, evaluation reports and control recordings. Start at the [Week 4 guide](Progress/Week4/README.md).

Week 5 adds Bluetooth Xbox control through the same walking policy, a foot-tactile research plan, and independent cart model validation. The release includes English code documentation, recorded evidence, and an eight-slide weekly presentation. Start at the [Week 5 guide](Progress/Week5/README.md).

Week 6 adds Xbox arm/hand control in MuJoCo, with faster arm/hand motion, walking at any held arm pose and simulation reset, plus a staged plan for future arm-pose training. It also records the first Jetson R25 bench connection and no-motor policy diagnostics. Start at the [Week 6 guide](Progress/Week6/README.md).

Week 7 contains six experimental R26 training rounds for higher foot clearance,
forward commands up to 0.20 m/s, and walking with held arm poses. It adds
explicit arm-reference observations, a live training monitor, matched gait
matrices and native-physics/export checks. The measured progress candidate is
Round 4 checkpoint 600; later checkpoint regressions are documented.
R25-300 remains the accepted baseline.
The current IMU is LSM6DSV16X; Moon's historical R25 runner needs a new driver
and the new policy interface before walking motor output.
Start at the [Week 7 guide](Progress/Week7/README.md).

Week 8 organizes the Jetson Xbox files used for the suspended left/right hand
tests and separates them from the no-motor R26 walking-policy shadow input.
It includes a labeled Xbox controller map and a handoff for Jaeun. Start at the
[Week 8 controller handoff](Progress/Week8/README.md).

Week 9 contains the December 10 two-week report, with embedded Xbox arm/hand
and guarded rollout videos, plus a current-versus-proposed R26 observation
comparison. Start at the [Week 9 report](Progress/Week9/README.md).

Week 10 includes the [R27 v11 policy and setup guide](Progress/Week10/policies/r27_v11_pre_torso_lab_fallback_20261215/README.md).
The original simulation checks passed for movement and foot clearance with fixed and moving arms.
Rearward lean remains in this version, which predates the torso-angle reward.

## Weeks

| Week | Code | Progress |
| --- | --- | --- |
| Week 1 | [Two-foot sensor setup](Progress/Week1/code/README.md) | [Slides and evidence](Progress/Week1/progress/README.md) |
| Week 2 | [Four-finger sensor setup](Progress/Week2/code/README.md) | [Slides, screenshots, and demo](Progress/Week2/progress/README.md) |
| Week 3 | [mjlab dual-grasp and eight-array demo](Progress/Week3/README.md) | [Weekly slides](Progress/Week3/Weekly_Progress_2026-10-29_mjlab_Tactile.pptx) and [migration report](Progress/Week3/Week3_Migration_Report.md) |
| Week 4 | [RL walking and robot-relative joystick](Progress/Week4/README.md) | [Acceptance report](Progress/Week4/docs/Acceptance_Report.md), [training history](Progress/Week4/docs/Training_History.md), and [results](Progress/Week4/results/README.md) |
| Week 5 | [Xbox control, tactile research, and cart validation](Progress/Week5/README.md) | [Weekly slides](Progress/Week5/Weekly_Progress_2026-11-12_Xbox_Tactile_Cart.pptx), [tactile plan](Progress/Week5/research/Foot_Tactile_Research_Plan.md), and [cart report](Progress/Week5/cart_validation/Validation_Report.md) |
| Week 6 | [Xbox walking/arms/hands and Jetson shadow input](Progress/Week6/code/README.md) | [Bench/controller progress](Progress/Week6/progress/README.md) and [arm training plan](Progress/Week6/Arm_Control_Plan.md) |
| Week 7 | [R26 reference-conditioned training](Progress/Week7/code/README.md) | [Training progress](Progress/Week7/progress/README.md) and [checks/results](Progress/Week7/results/README.md) |
| Week 8 | [Jetson Xbox controller and handoff](Progress/Week8/README.md) | [Labeled controller map](Progress/Week8/docs/xbox_controller_button_map.png) and [file checksums](Progress/Week8/code/SHA256SUMS) |
| Week 9 | [Video-deck build script](Progress/Week9/progress/build_report_with_videos.cjs) | [Report, videos, and build instructions](Progress/Week9/progress/README.md) |
| Week 10 | [Hardware-matched training plan](Progress/Week10/Training_Plan.md) | [R27 v11 model, inference and Viser](Progress/Week10/README.md) |

Weeks 1 and 2 separate runnable scripts in `code/` from reports in `progress/`. Week 3 keeps `start_demo.bat`, the README, report, slides, and selected media together, with implementation in `code/` and saved evidence in `results/`.

## Add a new week

1. Create `Progress/WeekN/code/` and `Progress/WeekN/progress/media/`.
2. Copy the two [README templates](templates/) into the corresponding folders and fill in the results and limitations.
3. Put runnable scripts in `code/`, the weekly PPTX in `progress/`, and screenshots or short recordings in `progress/media/`.
4. Review files before committing. Keep credentials, personal data, caches, and generated simulation outputs out of Git. For large videos or USD assets, use Git LFS or a separate storage link.
5. Run `git add Progress/WeekN README.md`, `git commit -m "Add Week N progress"`, and `git push`.

## Data interpretation

The Week 1 two-foot setup uses a provisional aggregate-force calibration. The Week 2 finger heatmaps and Week 3 hand/foot heatmaps are normalized geometry-based responses, not calibrated pressure or force measurements. Week 3 obtains physical grasp forces separately from the MuJoCo contact solver. See each week's README for details.

Week 4 preserves the Week 3 distance response and reports physical contact metrics separately. Its acceptance is limited to flat-ground simulation; it does not establish calibrated tactile pressure or hardware walking.

Week 5's tactile method remains a proposal awaiting labelled hardware data. Cart results use a diagnostic copy with assumed caster inertials because the original XML fails to compile. Robot-cart pushing remains next week's work.
