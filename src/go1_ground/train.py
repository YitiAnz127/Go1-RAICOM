"""Check the physical GPU and bind by UUID before CUDA initialization."""
import csv
import os
import subprocess


def bind_gpu(index, minimum):
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    print("Physical index, UUID, model, free MiB, utilization %\n" + raw, flush=True)
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        if int(row[0]) == index:
            if int(row[3]) < minimum:
                raise RuntimeError(f"GPU {index} now has only {row[3]} MiB free")
            os.environ["CUDA_VISIBLE_DEVICES"] = row[1]
            return dict(
                physical_index=index,
                uuid=row[1],
                name=row[2],
                free_mib=int(row[3]),
                utilization=int(row[4]),
            )
    raise RuntimeError("GPU index missing")
