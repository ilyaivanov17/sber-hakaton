from __future__ import annotations

import unittest

import torch

from src.torch_native.domain_losses import multi_kernel_mmd_loss, paired_sensor_info_nce_loss


class TestMultiKernelMMDLoss(unittest.TestCase):
    def test_identical_batches_have_zero_mmd(self) -> None:
        torch.manual_seed(11)
        values = torch.randn(24, 6)
        loss = multi_kernel_mmd_loss(values, values.clone())
        self.assertAlmostEqual(float(loss.item()), 0.0, places=7)

    def test_shifted_domains_have_positive_mmd(self) -> None:
        torch.manual_seed(12)
        source = torch.randn(48, 8)
        target = torch.randn(48, 8) + 1.25
        loss = multi_kernel_mmd_loss(source, target)
        self.assertGreater(float(loss.item()), 0.0)
        self.assertTrue(bool(torch.isfinite(loss).item()))

    def test_loss_is_permutation_invariant(self) -> None:
        torch.manual_seed(13)
        source = torch.randn(31, 5)
        target = torch.randn(27, 5) + 0.4
        first = multi_kernel_mmd_loss(source, target)
        source_order = torch.randperm(source.shape[0])
        target_order = torch.randperm(target.shape[0])
        second = multi_kernel_mmd_loss(source[source_order], target[target_order])
        self.assertTrue(torch.allclose(first, second, atol=1e-6, rtol=1e-6))

    def test_gradients_are_finite_and_reach_both_domains(self) -> None:
        torch.manual_seed(14)
        source = torch.randn(20, 4, requires_grad=True)
        target = (torch.randn(18, 4) + 0.8).requires_grad_(True)
        loss = multi_kernel_mmd_loss(source, target, fix_sigma=2.0)
        loss.backward()
        self.assertIsNotNone(source.grad)
        self.assertIsNotNone(target.grad)
        self.assertTrue(bool(torch.isfinite(source.grad).all().item()))
        self.assertTrue(bool(torch.isfinite(target.grad).all().item()))
        self.assertGreater(float(source.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(target.grad.abs().sum().item()), 0.0)

    def test_fixed_bandwidth_is_deterministic(self) -> None:
        torch.manual_seed(15)
        source = torch.randn(9, 3)
        target = torch.randn(7, 3)
        first = multi_kernel_mmd_loss(source, target, kernel_num=3, fix_sigma=1.5)
        second = multi_kernel_mmd_loss(source, target, kernel_num=3, fix_sigma=1.5)
        self.assertTrue(torch.equal(first, second))

    def test_low_precision_inputs_are_promoted_for_stable_distances(self) -> None:
        source = torch.randn(8, 3, dtype=torch.float16)
        target = torch.randn(6, 3, dtype=torch.float16)
        loss = multi_kernel_mmd_loss(source, target)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(loss).item()))

    def test_rejects_invalid_shapes_and_batches(self) -> None:
        with self.assertRaises(ValueError):
            multi_kernel_mmd_loss(torch.randn(4, 3), torch.randn(4, 3, 1))
        with self.assertRaises(ValueError):
            multi_kernel_mmd_loss(torch.randn(4, 3), torch.randn(4, 2))
        with self.assertRaises(ValueError):
            multi_kernel_mmd_loss(torch.empty(0, 3), torch.randn(2, 3))

    def test_rejects_non_finite_non_float_and_bad_kernel_parameters(self) -> None:
        with self.assertRaises(ValueError):
            multi_kernel_mmd_loss(torch.tensor([[float("nan")]]), torch.ones(1, 1))
        with self.assertRaises(TypeError):
            multi_kernel_mmd_loss(torch.ones(2, 2, dtype=torch.int64), torch.ones(2, 2, dtype=torch.int64))
        with self.assertRaises(ValueError):
            multi_kernel_mmd_loss(torch.ones(2, 2), torch.ones(2, 2), kernel_num=0)
        with self.assertRaises(ValueError):
            multi_kernel_mmd_loss(torch.ones(2, 2), torch.ones(2, 2), kernel_mul=1.0)
        with self.assertRaises(ValueError):
            multi_kernel_mmd_loss(torch.ones(2, 2), torch.ones(2, 2), fix_sigma=0.0)


    def test_paired_info_nce_aligns_target_rows_by_pair_id(self) -> None:
        source = torch.eye(4)
        target = source.clone()
        ids = ["pair-a", "pair-b", "pair-c", "pair-d"]
        order = [2, 0, 3, 1]
        shuffled_ids = [ids[index] for index in order]
        first = paired_sensor_info_nce_loss(source, target, ids, ids, temperature=0.1)
        aligned = paired_sensor_info_nce_loss(
            source, target[order], ids, shuffled_ids, temperature=0.1
        )
        mispaired = paired_sensor_info_nce_loss(
            source, target[order], ids, ids, temperature=0.1
        )
        self.assertTrue(torch.allclose(first, aligned, atol=1e-7, rtol=1e-7))
        self.assertGreater(float(mispaired.item()), float(first.item()))

    def test_paired_info_nce_has_finite_gradients(self) -> None:
        source = torch.randn(5, 6, requires_grad=True)
        target = (torch.randn(5, 6) + 0.3).requires_grad_(True)
        ids = [f"pair-{index}" for index in range(5)]
        loss = paired_sensor_info_nce_loss(source, target, ids, ids, temperature=0.2)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(source.grad).all().item()))
        self.assertTrue(bool(torch.isfinite(target.grad).all().item()))
        self.assertGreater(float(source.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(target.grad.abs().sum().item()), 0.0)

    def test_paired_info_nce_rejects_unverified_id_sets_and_bad_inputs(self) -> None:
        source = torch.randn(3, 4)
        target = torch.randn(3, 4)
        ids = ["a", "b", "c"]
        with self.assertRaises(ValueError):
            paired_sensor_info_nce_loss(source, target, ids, ["a", "b", "x"])
        with self.assertRaises(ValueError):
            paired_sensor_info_nce_loss(source, target, ids, ["a", "a", "c"])
        with self.assertRaises(ValueError):
            paired_sensor_info_nce_loss(source[:1], target[:1], ["a"], ["a"])
        with self.assertRaises(ValueError):
            paired_sensor_info_nce_loss(source, target, ids, ids, temperature=0.0)


if __name__ == "__main__":
    unittest.main()
