"""Second seed draw for the Go1 transfer panel."""
import importlib.util
from pathlib import Path
import sys


def _isolated_panel():
    # The original 4900-series protocol remains importable and unchanged in this process.
    path = Path(__file__).with_name("transfer_panel.py")
    name = f"{__package__}._transfer_5200_core"
    spec = importlib.util.spec_from_file_location(name, path)
    panel = importlib.util.module_from_spec(spec)
    sys.modules[name] = panel
    spec.loader.exec_module(panel)
    panel.SEEDS = (52000013, 52000067, 52000121, 52000173)
    panel.EXPECTED = {(layout, seed) for layout in panel.LAYOUTS for seed in panel.SEEDS}
    return panel

_panel = _isolated_panel()
