"""Local Go1 source layout. Keep old import names used by saved policies."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ("simulation", "locomotion", "outdoor", "raicom", "stairs",
          "hurdles", "imitation", "evaluation", "viewer")


def configure():
    """Expose the same module names as the server, without a global PYTHONPATH."""
    dirs = [ROOT, ROOT / "src", *(ROOT / "src" / group for group in GROUPS)]
    sys.path[:0] = [str(d) for d in dirs if str(d) not in sys.path]
