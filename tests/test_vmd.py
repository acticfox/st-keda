"""Unit tests for VMD decomposition."""

import unittest
import numpy as np
from src.vmd.decomposition import VMDDecomposer


class TestVMDDecomposer(unittest.TestCase):
    """Test cases for VMD algorithm."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.decomposer = VMDDecomposer(K=3, alpha=2000, tol=1e-7, max_iter=500)

    def test_decompose_synthetic_signal(self) -> None:
        """Test decomposition of synthetic multi-component signal."""
        # Create synthetic signal: trend + periodics + noise
        t = np.linspace(0, 10, 1000)
        trend = 0.5 * t
        periodic1 = 2 * np.sin(2 * np.pi * 0.5 * t)
        periodic2 = 1 * np.cos(2 * np.pi * 0.2 * t)
        noise = 0.1 * np.random.randn(len(t))

        signal = trend + periodic1 + periodic2 + noise

        # Decompose
        modes = self.decomposer.decompose(signal)

        # Check shape
        self.assertEqual(modes.shape, (3, len(signal)))

        # Check reconstruction
        reconstructed = self.decomposer.reconstruct(modes)
        self.assertEqual(len(reconstructed), len(signal))

        # Reconstruction error should be small
        reconstruction_error = np.mean((signal - reconstructed) ** 2)
        self.assertLess(reconstruction_error, 1.0)

    def test_decompose_real_workload_data(self) -> None:
        """Test decomposition of realistic workload pattern."""
        # Simulate workload with daily pattern, trend, and spikes
        t = np.linspace(0, 7 * 24, 7 * 24 * 4)  # 7 days, 15-min intervals
        base = 100 + 20 * np.sin(2 * np.pi * t / 24)  # Daily cycle
        trend = 5 * t / (7 * 24)  # Slight growth trend
        spikes = 50 * np.exp(-((t % 24 - 12) ** 2) / 4)  # Noon spikes
        noise = 5 * np.random.randn(len(t))

        signal = base + trend + spikes + noise

        # Decompose
        modes = self.decomposer.decompose(signal)

        # Should produce 3 modes
        self.assertEqual(modes.shape[0], 3)

        # Sum of modes should approximate signal
        reconstructed = np.sum(modes, axis=0)
        corr = np.corrcoef(signal, reconstructed)[0, 1]
        self.assertGreater(corr, 0.8)  # High correlation

    def test_get_modes(self) -> None:
        """Test retrieving modes and frequencies."""
        signal = np.random.randn(200)
        modes = self.decomposer.decompose(signal)

        retrieved_modes, omegas = self.decomposer.get_modes()

        np.testing.assert_array_equal(retrieved_modes, modes)
        self.assertEqual(len(omegas), 3)
        self.assertTrue(all(0 <= omega <= 0.5 for omega in omegas))

    def test_edge_case_constant_signal(self) -> None:
        """Test decomposition of constant signal."""
        signal = np.ones(100) * 5.0

        modes = self.decomposer.decompose(signal)

        # Reconstructed should be constant
        reconstructed = self.decomposer.reconstruct(modes)
        self.assertTrue(np.allclose(reconstructed, 5.0, atol=1.0))

    def test_edge_case_zero_signal(self) -> None:
        """Test decomposition of zero signal."""
        signal = np.zeros(100)

        modes = self.decomposer.decompose(signal)

        # Reconstructed should be zero
        reconstructed = self.decomposer.reconstruct(modes)
        self.assertTrue(np.allclose(reconstructed, 0.0, atol=1e-6))


if __name__ == '__main__':
    unittest.main()
