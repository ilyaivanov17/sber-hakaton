"""Quick timing probe for one Pack_3 M13 fit at different thread counts."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

import team_m25_source_attribution_runner as r


def main() -> None:
    for threads in (4, 8):
        torch.set_num_threads(threads)
        t0 = time.perf_counter()
        data = r.load_pack("Pack_3", threads)
        t1 = time.perf_counter()
        dates = data["dates"]
        test_date = "2026-10-16"
        train_indices = [i for i, d in enumerate(dates) if d != test_date]
        test_indices = [i for i, d in enumerate(dates) if d == test_date]
        inner_dates = sorted({dates[i] for i in train_indices})
        t2 = time.perf_counter()
        res = r.fit_predict(
            "M13", data, "Pack_3", "A", "B",
            [i for i in train_indices if dates[i] != inner_dates[0]],
            [i for i in train_indices if dates[i] == inner_dates[0]],
            42, max_epochs=10, batch_size=128, patience=6,
            lr=1e-3, wd=1e-4, dropout=0.2,
            inner_validation={"indices": [i for i in train_indices if dates[i] == inner_dates[0]]},
            perm_train=None, perm_test=None,
        )
        t3 = time.perf_counter()
        print({"threads": threads, "load_s": round(t1 - t0, 2), "prep_s": round(t2 - t1, 2),
               "fit_10ep_s": round(t3 - t2, 2), "best_epoch": res["best_epoch"], "val_bacc": res["best_validation_balanced_accuracy"]})


if __name__ == "__main__":
    main()
