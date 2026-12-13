"""Scene IDs are stable across the Windows entry, CLI and desktop viewer."""
import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Scene:
    number: int
    case: str
    title: str
    group: str
    hint: str

    @property
    def mode(self):
        if self.case == "passage":
            return "轨迹回放"
        if self.case in ("manual", "motion"):
            return "手动控制"
        if self.case == "imitate":
            return "合成输入"
        if self.number >= 16:
            return "实验仿真"
        return "实时仿真"


SCENES = (
    Scene(1, "sidewalk", "人行道绕行", "日常行走", "沿铺装路面前进，绕过路桩并跨过接缝。"),
    Scene(2, "indoor", "室内家具", "日常行走", "从桌椅之间穿过，观察转向时的净空。"),
    Scene(3, "threshold", "跨越门槛", "日常行走", "通过门框，观察前后足越过门槛的动作。"),
    Scene(4, "ramp", "缓坡上行", "日常行走", "从平地进入斜坡，观察上坡和回正。"),
    Scene(5, "curb", "单级路缘", "日常行走", "从低处登上路缘并继续前行。"),
    Scene(6, "pedestrian", "行人横穿", "避障与停车", "行人横穿时减速避让，通道恢复后再前进。"),
    Scene(7, "edge", "临边停车", "避障与停车", "目标在平台外侧。观察制动和持续停车，黄色标记为边缘。"),
    Scene(8, "depth_loss", "深度失效恢复", "避障与停车", "模拟深度数据暂时中断，观察停车与恢复。"),
    Scene(11, "ridge_series", "连续凸起", "户外地形", "连续越过不同宽度和高度的凸起。"),
    Scene(12, "uneven_tiles", "不规则铺面", "户外地形", "左右脚面对交错的板块和不同落脚高度。"),
    Scene(13, "hills", "百米上下坡", "户外地形", "连续十段坡道和错落路面。可调至 4 倍速。"),
    Scene(14, "pavement", "百米硬地", "户外地形", "连续百米硬地，含不规则板块和凸起。"),
    Scene(15, "passage", "挡板与三级台阶", "RAICOM", "同一 9 cm 三级台阶的两条已录轨迹。橙色直接切换，青色减速对齐。"),
    Scene(0, "manual", "低速手动", "手动与模仿", "W / S 调速　A / D 转向　空格停车　P 暂停"),
    Scene(9, "motion", "全向手动", "手动与模仿", "W / S 前后　Q / E 侧移　A / D 转向　空格停车"),
    Scene(10, "imitate", "动作跟随", "手动与模仿", "用合成关键点驱动蹲起、变频踏步和举手转向。"),
    Scene(16, "survey", "混合地面", "地形实验", "16.5 米多地形短程，使用局部坡面拟合。"),
    Scene(17, "survey100", "百米混合地面", "地形实验", "六段连续高程场，中途不重置。"),
    Scene(18, "survey", "反馈候选", "地形实验", "与 16 使用同一初始条件，改用实验反馈。默认权重不变。"),
)
BY_ID = {item.number: item for item in SCENES}
STANDARD = ("indoor", "threshold", "sidewalk", "ramp", "curb", "pedestrian", "edge", "depth_loss")
SURFACES = {"mixed": "混合地形", "ripples": "起伏地", "roots": "凸脊",
            "cross_slope": "横坡", "rubble": "碎凸块"}
FIELD = ("survey", "survey100")
MANUAL = ("manual", "motion")
LIMITS = {"survey": 76., "survey100": 390., "hills": 380., "pavement": 380.}


def scene_args(item, seed=186701, *, stress=False, surface="mixed"):
    return argparse.Namespace(scene=item, case=item.case, seed=seed, stress=stress,
                              seconds=LIMITS.get(item.case, 40.), surface=surface,
                              field_policy="candidate" if item.number == 18 else "classic",
                              transfer=False, model=None, headless=False)


def parse(argv=None):
    import math
    p = argparse.ArgumentParser(description="Go1 行走仿真 · 不连接实机")
    p.add_argument("number", type=int, choices=sorted(BY_ID), nargs="?", help="场景编号 0–18")
    p.add_argument("--list", action="store_true", help="列出全部场景")
    p.add_argument("--check", action="store_true", help="检查发布资源的完整性")
    p.add_argument("--case", choices=tuple(dict.fromkeys(s.case for s in SCENES)))
    p.add_argument("--surface", choices=SURFACES)
    p.add_argument("--field-policy", choices=("classic", "long", "candidate"))
    p.add_argument("--seed", type=int, default=186701)
    p.add_argument("--seconds", type=float)
    p.add_argument("--model", type=Path)
    p.add_argument("--headless", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--transfer", action="store_true")
    group.add_argument("--stress", action="store_true")
    a = p.parse_args(argv)
    if a.check:
        from src.resources import check
        print(f"Go1 资源校验通过，共 {check()} 个文件。")
        return None
    if a.list:
        for n, s in sorted(BY_ID.items()):
            print(f"{n:02}  {s.title}  ·  {s.mode}  ({s.case})")
        return None
    if a.number is not None and a.case:
        p.error("场景编号与 --case 只能选一种")
    if not 0 <= a.seed <= 2_147_483_647:
        p.error("--seed 应为 0 至 2147483647 之间的整数")
    if a.number is None:
        n = next(s.number for s in SCENES if s.case == (a.case or "sidewalk"))
        if a.case == "survey" and a.field_policy == "candidate":
            n = 18
    else:
        n = a.number
    if n == 16 and a.field_policy == "candidate":
        n = 18
    a.scene = BY_ID[n]
    a.case = a.scene.case
    if a.seconds is None:
        a.seconds = LIMITS.get(a.case, 40.)
    if not math.isfinite(a.seconds) or a.seconds <= 0:
        p.error("--seconds 必须为有限正数")
    if a.case in FIELD:
        if a.model or a.transfer or (a.surface and a.case == "survey100"):
            p.error("地形实验单独选择策略，只有短程实验支持 --surface")
        if n == 18 and a.field_policy not in (None, "candidate"):
            p.error("场景 18 使用 candidate，其他策略请选择 16")
        a.field_policy = a.field_policy or ("candidate" if n == 18 else "classic")
        a.surface = a.surface or "mixed"
    elif a.field_policy or a.surface:
        p.error("--surface 和 --field-policy 仅用于混合地面")
    elif a.case not in STANDARD and (a.stress or a.transfer):
        p.error("这个场景没有对应的扰动或迁移测试")
    elif a.stress and a.case in ("sidewalk", "indoor"):
        p.error("这个场景没有扰动组，可选 3–8、16–18")
    elif a.transfer:
        from go1_ground import transfer_panel, transfer_validation
        if a.case not in transfer_panel.BASES or a.seed not in (*transfer_panel.SEEDS, *transfer_validation._panel.SEEDS):
            p.error("--transfer 需要已登记的场景和种子，例如 --case ramp --transfer --seed 49000019")
    elif a.case in (*MANUAL, "imitate", "passage") and a.model:
        p.error("--model 仅用于加载地形视觉模型")
    return a
