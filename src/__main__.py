"""Run a local project script by its original module name."""
import runpy
import sys
from . import ROOT, GROUPS, configure


def main():
    configure()
    scripts = {p.stem: p for group in GROUPS for p in (ROOT / "src" / group).glob("*.py")}
    if len(sys.argv) < 2 or sys.argv[1] in ("--help", "-h"):
        print("python -m src <脚本名> [参数]  ·  在 go1 项目目录中使用")
        for group in GROUPS:
            print(group, " ".join(sorted(k for k, v in scripts.items() if v.parent.name == group)))
        return
    name = sys.argv.pop(1).removesuffix(".py")
    if name not in scripts:
        raise SystemExit(f"没有找到脚本 {name}，可用 python -m src --help 查看目录。")
    runpy.run_module(name, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
