# R27 v11 — 加躯干角度 reward 之前的实验备选

这是用户指定的旧版：`r27.moving_home_turn_rehearsal.v11`，`model_199.pt`。
前进、后退、左右转、动作切换、脚间隙和碰撞通过了当时的完整仿真验收。
**没有新增的躯干角度 reward，后倾仍存在；不满足后来新增的躯干验收。**
V20 继续补训；这个包单独提供给实验室取用，不替换 V20 的自动验收和选模。

## 明天取用

切换到 GitHub 分支 `codex/r27-v11-lab-fallback-20261215`，保留仓库的 `Progress/Week4`、`Week6`、`Week7` 和 `Week10` 目录。

```bash
git clone --branch codex/r27-v11-lab-fallback-20261215 --single-branch https://github.com/Auspr7ng/mars-weekly-progress.git
cd mars-weekly-progress/Progress/Week10
python policies/r27_v11_pre_torso_lab_fallback_20261215/infer.py --self-test
python policies/r27_v11_pre_torso_lab_fallback_20261215/verify_package.py
```

仅推理需要 NumPy；不需要训练环境或 CUDA。导出文件的归一化已内置：

| 文件 | 用途 |
| --- | --- |
| `policy.pt` | TorchScript；`torch.jit.load(..., map_location="cpu").eval()`，输入 float32 `[batch,445]` |
| `policy.onnx` | ONNX opset17，输入 `observation`，输出 `raw_action`，动态 batch |
| `actor.npz`、`infer.py` | NumPy 推理实现；便于现有实验程序接入 |
| `model_199.pt` | 原始 RSL-RL 训练 checkpoint，不是 TorchScript |
| `actor_contract.json`、`inference_contract.json` | 445维输入布局、22关节顺序、归一化与动作约定 |
| `action_contract.json` | 原始关节 Home、残差幅度、滤波、速度和位置限制 |
| `observation_reference.py` | 原始单帧缩放与5帧历史构建参考，不访问硬件 |
| `dynamics/` | 训练时的模型与 Home 原件 |
| `training_source.zip`、`run.json` | 已核对77个源文件哈希的原始训练快照和 reward 配置 |
| `validation/`、`validation_summary.json` | 同一 checkpoint 的原始完整验收证据 |
| `SHA256SUMS.txt` | 包内文件完整性校验 |

输入是按 term 分组的5帧历史，每个 term 内从旧到新；reset 重复首帧。
**445输入，22原始输出，仅第10–21列的12个腿输出用于腿控制。**
先裁剪全部22输出到 `[-1,1]`，完整22维裁剪输出用于 `last_action` 历史；手臂目标来自独立的10维 arm reference。
关节位置是相对保存 Home 的弧度偏移，gyro 为 body frame rad/s 后乘0.25，关节速度乘0.05；其余约定见 contract。
不要把命令速度作为真实状态输入，也不要按整帧交错拼接历史。

## 仿真 Viser / Xbox

使用仓库 Week4 已兼容的 Python3.11 / CUDA 环境；依赖见 [Week4 requirements](../../../Week4/code/requirements.txt) 和 [Week6 requirements](../../../Week6/code/requirements.txt)。

```bash
cd Progress/Week10
python policies/r27_v11_pre_torso_lab_fallback_20261215/start_simulation.py --port 8090
```

Windows 可设置 `WEEK10_PYTHON` 为已有环境的 python.exe，再运行 `open_v11_fallback.bat`。
页面为 `http://127.0.0.1:8090/`。可选 Xbox 或 Browser panel，浏览器面板可设置七种手臂姿态、前后退与转向。
Xbox 启动时居中摇杆并释放按钮以启用；左摇杆行走，右摇杆调手臂，B 停止。
启动器只加载本包 checkpoint，不改当前训练选模。

## 原始验收范围与已知限制

三个强噪声种子9742/11742/22742 × 七种姿态 × 固定/运动手臂 × 每姿态4次起步：

- 20秒前进336/336、后退168/168、动作切换的全部1512段通过。
- 最小脚间隙21.158mm（门槛20mm）；最差平均内八2.880°，峰值4.783°；双脚接触和交叉均为0。
- 20秒前进最大侧漂146.772mm（门槛150mm）。独立 native MuJoCo14/14通过。
- 还有原始长程、随机起步与无噪声复核，详见原始 JSON。

上述为已存档 rollout 的同模型哈希复核，不是今天重新跑完的强噪声测试。
新增20秒静站及躯干角度标准不在旧验收范围内。后续诊断曾测得运动手臂后倾峰值约20.56°，见 [后倾记录](Known_Torso_Limitation.md)。
此包没有实机标定或驱动验收；包含的是仿真模型、推理接口和仿真入口。
