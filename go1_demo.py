"""Windows and command-line entry for the local Go1 simulator."""
from pathlib import Path
import os
import sys
import traceback

from src import configure
from src.viewer.catalog import parse


def main():
    configure()
    args = parse()
    if args is None:
        return 0
    if args.headless:
        from src.viewer.runner import run
        run(args)
        return 0
    from src.viewer.desktop import show
    return show(args)


def startup_error():
    detail = traceback.format_exc()
    if sys.stderr is not None:
        print(detail, file=sys.stderr)
    if os.name == "nt" and sys.stderr is None:
        import ctypes
        folder = Path(__file__).resolve().parent
        msg = f"请检查 Go1 运行环境或模型文件。\n\n目录  {folder}\n解释器  {sys.executable}\n\n{detail[-1700:]}"
        ctypes.windll.user32.MessageBoxW(None, msg, "Go1 仿真启动失败", 0x10)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        startup_error()
        sys.exit(1)
