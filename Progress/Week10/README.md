# Week 10: hardware-matched R26 training plan

This week starts from the [December 10 sim-to-real report](../Week9/README.md)
and the [selected R26 simulation candidate](../Week7/README.md). The task is to
implement and train a **new, versioned policy interface** whose actor inputs can
be constructed from the existing Jetson IMU, 22 servo encoders, Xbox controller,
and software state. No new robot sensor is assumed.

Read the [training and evaluation plan](Training_Plan.md) before running PPO.
It includes the observation table, Windows/Gilbreth handoff, acceptance gates,
and a ready-to-paste Codex brief. This folder is a plan, **not** a trained
checkpoint or permission to deploy a policy to the motors.

Current state: planning only. The 445-input interface, sensor parity checks,
dynamic-arm curriculum, and domain randomization remain to be implemented.
