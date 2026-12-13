"""Use the full local manifests when installed, otherwise use the portable viewer subset."""
import hashlib
import json
from src import ROOT


def settings(*, prior=False):
    loc = "go1_selected_b/candidate.json" if prior else "active_go1.json"
    path = ROOT / "runs" / loc
    if not path.exists():
        path = ROOT / "runs/viewer.json"
    return json.loads(path.read_text(encoding="utf-8"))


def check():
    cfg = json.loads((ROOT / "runs/viewer.json").read_text(encoding="utf-8"))
    checks = cfg["sha256"]
    failed = []
    for name, digest in checks.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            failed.append(f"缺少资源  {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            failed.append(f"文件内容与发布清单不符  {name}")
    if failed:
        raise RuntimeError("\n".join(failed))
    return len(checks)
