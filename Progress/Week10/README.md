# Week10 — R27 v11 实验备选

此分支提供用户指定的**加躯干角度 reward 之前、旧运动与脚部验收全部通过的 v11**。

模型、TorchScript / ONNX / NumPy 导出、输入关节映射、原始验收和启动说明均在 [v11 备选包](policies/r27_v11_pre_torso_lab_fallback_20261215/README.md)。

```bash
cd Progress/Week10
python policies/r27_v11_pre_torso_lab_fallback_20261215/infer.py --self-test
python policies/r27_v11_pre_torso_lab_fallback_20261215/verify_package.py
python policies/r27_v11_pre_torso_lab_fallback_20261215/start_simulation.py --port 8090
```

仿真使用原 Week4/Week6 环境，Windows 可运行 `open_v11_fallback.bat`。仅 NumPy 推理不需要 CUDA。

三个强噪声种子、七种姿态、固定和运动手臂：20秒前进336/336、后退168/168、切换段1512/1512；最小脚间隙21.158mm，双脚接触/交叉0。今天另复跑 native14/14并验证导出数值与启动入口。

**v11 后倾仍存在，不满足后来新增的躯干角度及20秒静站验收。** V20 在本地独立继续补训，没有被本次上传覆盖。此分支未声明实机标定或驱动已验证。

原计划见 [Training Plan](Training_Plan.md)。
