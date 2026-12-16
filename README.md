# Unitree Go1 四足机器人行走仿真

在电脑上用 MuJoCo 控制 Go1，观察它如何在不同地形上保持平衡、绕开障碍、上下台阶和跨杆。项目提供 **24 个场景**，可手动控制，也可自动跑完整路线，逐帧查看失稳位置。

[下载 go1-walk-1216](https://github.com/YitiAnz127/unitree-Go1/archive/refs/tags/go1-walk-1216.zip) · [场景与操作](#场景与操作) · [仿真结果](docs/EVALUATION.md) · [逐条记录](results/trials.csv)

![Go1 在不规则铺面上的仿真窗口](docs/preview.png)

## 快速开始

已在 Windows 11 和 64 位 Python 3.13 上验证。仓库自带推理权重，无需训练、CUDA 或实体机器人。图形窗口需要支持 OpenGL 的显卡驱动。

下载并解压，进入含有 `go1_demo.py` 的目录。在该目录打开 PowerShell，首次运行执行以下命令。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\启动Go1仿真.cmd --check
.\启动Go1仿真.cmd 23
```

看到“Go1 资源校验通过”后，最后一条命令会打开连续赛道。以后双击 [启动Go1仿真.cmd](启动Go1仿真.cmd) 即可从窗口选择场景。

## 场景与操作

| 想看什么 | 场景编号 | 内容 |
|---|---|---|
| 整程衔接 | **23** | 跳障、绕挡板、过台阶、四站经停、返程与停靠 |
| 复杂地形 | **17、18** | 六段连续百米、短程自适应平衡 |
| 单项动作 | 21、22 | 上下三级台阶、跨杆与落地 |
| 避障与恢复 | 6–8、19、20 | 行人横穿、临边停车、深度中断、林间绕行、侧推恢复 |
| 手动控制与模仿 | 0、9、10 | 低速行走、全向行走、合成关键点动作跟随 |
| 日常与户外 | 1–5、11–14、16 | 家具、路缘、门槛、坡道、凸起与混合地面 |
| 轨迹回放 | 15 | 对照两条已录制的挡板与台阶路线 |

- **手动控制**用 W / S 调速，A / D 转向，空格停车。9 号场景还可用 Q / E 侧移。
- **查看动作**用 P 暂停，暂停后按左右方向键逐帧查看。C 切换机位，R 用相同条件重来。
- **切换条件**可在窗口设置中修改随机种子、地形或扰动。重置后从相同初始条件开始。

### 命令行复测

```powershell
.\启动Go1仿真.cmd --list
.\启动Go1仿真.cmd 17 --stress --seed 24621015
.\启动Go1仿真.cmd 23 --stress --headless
```

`--stress` 启用困难条件，`--seed` 固定场景，`--headless` 关闭图形输出。17 和 23 号场景可查看输出中的 `stable` 判断是否通过并站稳。

## 最终结果

| 仿真任务 | 通过次数 | 通过率 |
|---|---:|---:|
| 困难连续赛道 | 180 / 192 | 93.8% |
| 困难百米 | 240 / 320 | 75.0% |
| 独立困难百米复测 | 122 / 160 | 76.3% |
| 短程混合地形 | 420 / 480 | 87.5% |
| 三级台阶 | 467 / 480 | 97.3% |
| 跨杆并停车 | 843 / 960 | 87.8% |

表内为 Linux 上的 MuJoCo 仿真结果。连续赛道使用登记布局与模拟定位，不含抓取。低摩擦和大起伏路面仍可能导致失稳或关节越限，未经实机验证。详细判据和 Windows 复测见[仿真结果](docs/EVALUATION.md)。

[推理清单](runs/viewer.json)列出本版使用的模型、配置和资源摘要。不同任务复用部分已有权重，请保留仓库目录结构。

## 资源来源

使用 [Weeble](https://github.com/mottopanikeiku/weeble/tree/60878341072256ccc68f6118ec23a298c55e1bb9) 的推理代码、步态和 Go1 资源，保留 [MIT 许可](vendor/weeble/LICENSE)。另见[模型来源](vendor/weeble/assets/go1/walk.provenance.json)、[MuJoCo Menagerie 许可](vendor/weeble/assets/go1/LICENSE-Menagerie)和 [MuJoCo Playground 许可](vendor/weeble/assets/go1/LICENSE-Playground)。
