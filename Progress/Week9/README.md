# Week 9: December 10, 2026 report

This week combines the R26 simulation findings, Xbox arm/hand control footage,
and the guarded Jetson rollout into a short presentation. The
[video-enabled PowerPoint and its build instructions](progress/README.md) are
under `progress/`. The updated [controller image](docs/xbox_controller_button_map_report_2026-12-10.png)
is under `docs/`.

The current R26 actor consumes true simulated body velocity, while the guarded
Jetson rollout used a fixed-zero body-velocity observation. The next training
proposal removes unavailable actor inputs and uses only the existing IMU,
22 servo encoders, and Xbox/software commands. It has **not** been trained or
validated on hardware.
