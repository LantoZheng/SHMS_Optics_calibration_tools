"""Generate a small synthetic SHMS example with known foil and hole labels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from SHMS_Optics_calibration_tools.pass1_indexing import PASS1_SCALE


def write_example(output):
    rng = np.random.default_rng(271)
    n = 320
    delta = np.tile(rng.uniform(-12, 9, n), 2)
    truth = np.repeat([10, 20], n)
    centers = np.array([[0, -0.16, 0, 0], [0, 0.16, 0, 0]])
    fp4 = centers[truth // 10 - 1] + rng.normal(0, 0.013, (2 * n, 4))
    flow = np.column_stack(
        [
            0.15 * delta + rng.normal(0, 0.008, 2 * n),
            5 * fp4[:, 1],
            rng.normal(0, 0.009, (2 * n, 3)),
        ]
    )
    output.mkdir(parents=True)
    np.savez(
        output / "events.npz",
        event_uid=np.arange(2 * n),
        fp4=fp4 * PASS1_SCALE,
        delta_percent=delta,
        flow=flow,
    )
    mc_labels = np.repeat([10, 20], 180)
    mc = centers[mc_labels // 10 - 1] + rng.normal(0, 0.013, (len(mc_labels), 4))
    np.savez(
        output / "mc.npz",
        fp4=mc * PASS1_SCALE,
        thrown_delta_percent=rng.uniform(-12, 10, len(mc)),
        joint_class_id=mc_labels,
        entry=np.arange(len(mc)),
    )
    pd.DataFrame(
        dict(joint_class_id=[10, 20], foil_id=[0, 1], hole_col=[0, 1], hole_row=[0, -1])
    ).to_csv(output / "classes.csv", index=False)
    return truth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_example(parser.parse_args().output)
