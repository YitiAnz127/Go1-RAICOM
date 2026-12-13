# Unitree Go1 行走仿真

在一个桌面窗口里控制 Go1、观察它绕开障碍、比较两条台阶轨迹，或测试连续百米地形。项目使用 MuJoCo，在本机运行。19 个入口所需的推理资源随仓库提供，无需训练、CUDA、相机或实体机器人。

![Go1 在不规则铺面上的实际桌面窗口](docs/preview.png)

## 快速开始

在 Windows 11、64 位 Python 3.13 下验证。首次使用时，在仓库根目录打开 PowerShell。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe go1_demo.py --check
.\启动Go1仿真.cmd
```

以后双击 [启动Go1仿真.cmd](启动Go1仿真.cmd) 即可。启动器优先使用环境变量 `GO1_PY` 指定的 Python，其次查找项目的 `.venv`、本地解释器配置和系统 Python。图形界面需要能创建 OpenGL 上下文的显卡驱动。遇到启动错误时，在已安装依赖的环境执行 `python go1_demo.py` 查看详细信息。

### 怎么操作

- 单击左侧场景名称直接切换。换场景时会停止旧仿真，清空该场景的回看记录。
- 拖动旋转镜头，滚轮缩放，双击复位视角。按 **C** 切换机位，**F11** 全屏，**Esc** 退出全屏。
- **P** 播放或暂停，**R** 从相同初始条件重来。暂停后用 **← / →** 看相邻帧。自动场景可以拖动时间轴回看已模拟的部分。手动模式只保留当前状态。
- 手动控制用 **W / S** 调速、**A / D** 调转向、**空格** 停车。全向模式还支持 **Q / E** 侧移和倒退。其他场景用空格暂停。
- 在设置里调整种子、可用的扰动项和地形，或隐藏数据、装饰和辅助标线。改变场景条件会重新开始。播放倍率只影响显示节奏，物理积分步长不变。

### 场景

| 编号 | 用途 | 内容 |
|---|---|---|
| 0、9 | 手动 | 低速控制、全向运动 |
| 1–5 | 日常行走 | 人行道绕行、室内家具、门槛、缓坡和路缘 |
| 6–8 | 避障与停车 | 行人横穿、临边停车、深度中断与恢复 |
| 10 | 动作跟随 | 合成关键点驱动蹲起、踏步与转向 |
| 11–14 | 户外地形 | 连续凸起、不规则铺面、百米上下坡与百米硬地 |
| 15 | RAICOM 轨迹回放 | 同一场景的两条 50 Hz 轨迹。A 直接切换，B 先减速对齐。可分别跟随 A、B |
| 16、17 | 混合地形实验 | 16.5 米短程与六段连续百米高程场 |
| 18 | 反馈策略实验 | 与 16 选择同一地面、种子和难度，对比控制效果 |

场景 7 的目标点在平台外，观察重点是停车。场景 15 在两条记录结束时分别保留末帧，早停一侧会静止。场景 16–18 的地面是刚性高程场。模型能力和已知回退详见[仿真评估](docs/EVALUATION.md)。

## 命令行

下列命令使用已安装依赖的 Python，从项目根目录执行。Windows 启动器也接受同一组参数。

```bash
python go1_demo.py --list
python go1_demo.py 15
python go1_demo.py 12 --headless --seconds 8
python go1_demo.py --case ramp --seed 9100067 --stress --headless
python go1_demo.py 16 --surface mixed --seed 186701 --headless
python go1_demo.py 18 --surface mixed --seed 186701 --headless
python go1_demo.py 17 --stress --headless
```

`--headless` 关闭画面，直接执行物理仿真或复核已录轨迹。在自动行走场景中，`--seconds` 是时限，目标到达、碰撞或失稳可能提前结束。用 `--help` 查看参数。程序退出成功表示执行完成，判断行走结果还要看 `reached`、`fallen`、`collision`、`stable` 等输出。

## 目录与验证

| 位置 | 用途 |
|---|---|
| [go1_demo.py](go1_demo.py) · [src/viewer](src/viewer) | 启动入口、场景目录、画面和时间轴 |
| [src/simulation](src/simulation) · [src/locomotion](src/locomotion) | Go1 仿真、关节限值、步态与运动策略 |
| [src/go1_ground](src/go1_ground) · [src/outdoor](src/outdoor) | 深度、地面、负载与连续路线 |
| [src/raicom](src/raicom) · [src/stairs](src/stairs) · [src/hurdles](src/hurdles) | 巡检任务、台阶与跨越实验 |
| [src/imitation](src/imitation) · [src/evaluation](src/evaluation) | 动作跟随与评估脚本 |
| [runs/viewer.json](runs/viewer.json) · [go1_hardware.json](go1_hardware.json) | 可移植的仿真清单、资源 SHA-256 与 Go1 参数 |
| [tests](tests) · [vendor/weeble](vendor/weeble) | 自动检查与第三方模型资源 |

```bash
python go1_demo.py --check
python -m unittest discover -t . -s tests
python -m tests.check_desktop
python -m src imitation_replay --selfcheck
```

桌面检查使用隐藏窗口，需图形环境。关节训练测试还需要 PyTorch 和 Stable-Baselines3，缺少时自动跳过该组。验证版本为 PyTorch 2.8.0 和 Stable-Baselines3 2.7.0。

**发布范围**　公开包包含运行 19 个入口的文件及研究源码。训练和竞赛专项的原始记录、优化器状态、赛题原图、外部视频和本地配置不随包发布。部分研究脚本需要原实验数据和额外依赖，不能单靠桌面版重建全部训练。使用 `python -m src --help` 查看脚本分组。

## 资源来源

仿真使用 [Weeble 固定版本](https://github.com/mottopanikeiku/weeble/tree/60878341072256ccc68f6118ec23a298c55e1bb9) 的推理代码、步态和 Go1 资源，保留 [MIT 许可](vendor/weeble/LICENSE)。模型来源与上游版本见[资源记录](vendor/weeble/assets/go1/walk.provenance.json)、[MuJoCo Menagerie 的 Go1 许可](vendor/weeble/assets/go1/LICENSE-Menagerie) 和 [MuJoCo Playground 许可](vendor/weeble/assets/go1/LICENSE-Playground)。界面中的配色、装饰与部分前景遮挡淡化只作用于显示副本，不改变控制器输入和碰撞几何。
