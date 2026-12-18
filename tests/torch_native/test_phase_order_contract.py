from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.torch_native.preprocessing.normalization import (
    OBSERVED_PHASE_CYCLE,
    OBSERVED_PHASE_ORDER,
)


class TestObservedPhaseOrderContract(unittest.TestCase):
    def test_baseline_protocol_expected_segment_order_matches_observed_order(self) -> None:
        config_path = Path(__file__).resolve().parents[2] / "configs" / "baseline_protocol.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        reference = config["official_preprocessing_reference"]
        self.assertEqual(
            tuple(reference["segments_expected_in_order"]),
            OBSERVED_PHASE_ORDER,
        )
        self.assertEqual(OBSERVED_PHASE_ORDER, ("purge", "analyte", "air"))

    def test_observed_cycle_contract(self) -> None:
        self.assertEqual(OBSERVED_PHASE_CYCLE, "1")


if __name__ == "__main__":
    unittest.main()
