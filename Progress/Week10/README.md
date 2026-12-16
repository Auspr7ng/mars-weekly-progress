# Week10 — R27 v11 实验备选

从 main 直接获取 R27 v11。该版本通过了原有的运动和脚部仿真验收，训练时尚未加入躯干角度 reward。

模型、TorchScript / ONNX / NumPy 导出、输入关节映射、原始验收和启动说明均在 [v11 备选包](policies/r27_v11_pre_torso_lab_fallback_20261215/README.md)。

```bash
cd Progress/Week10
python policies/r27_v11_pre_torso_lab_fallback_20261215/infer.py --self-test
python policies/r27_v11_pre_torso_lab_fallback_20261215/verify_package.py
python policies/r27_v11_pre_torso_lab_fallback_20261215/start_simulation.py --port 8090
```

仿真使用原 Week4/Week6 环境，Windows 可运行 `open_v11_fallback.bat`。仅 NumPy 推理不需要 CUDA。

三个强噪声种子、七种姿态、固定和运动手臂：20秒前进336/336、后退168/168、切换段1512/1512；最小脚间隙21.158mm，双脚接触/交叉0。2026-12-15 复跑 native14/14并验证导出数值与启动入口。

**v11 后倾仍存在，不满足后来新增的躯干角度及20秒静站验收。** 实机标定和驱动仍需单独验证。

原计划见 [Training Plan](Training_Plan.md)。
