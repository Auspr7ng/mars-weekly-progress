# Week 10 R27 v11 laboratory fallback

R27 v11 is available directly from `main`. It passed the original locomotion and foot-motion checks in simulation. This version was trained before the torso-angle reward was introduced.

The [v11 fallback bundle](policies/r27_v11_pre_torso_lab_fallback_20261215/README.md) includes the model, TorchScript, ONNX and NumPy exports, the input joint mapping, the original validation results and launch instructions.

```bash
cd Progress/Week10
python policies/r27_v11_pre_torso_lab_fallback_20261215/infer.py --self-test
python policies/r27_v11_pre_torso_lab_fallback_20261215/verify_package.py
python policies/r27_v11_pre_torso_lab_fallback_20261215/start_simulation.py --port 8090
```

Simulation uses the existing Week 4 and Week 6 environment. On Windows, use `open_v11_fallback.bat`. NumPy inference runs on the CPU.

Across three high-noise seeds and seven poses with held and moving arms, all 336 twenty-second forward trials, 168 reverse trials and 1,512 transition segments passed. The minimum foot gap was 21.158 mm, with zero foot-to-foot contacts or crossings. On December 15, 2026, all 14 native MuJoCo checks passed again. The export outputs and simulation launcher were also verified.

**R27 v11 still leans backward and falls short of the later torso-angle and 20-second standing criteria.** Hardware calibration and the motor runner require separate verification.

See the [original training plan](Training_Plan.md).
