"""Variational Mode Decomposition (VMD) implementation.

This module implements the VMD algorithm using the alternating direction method of
multipliers (ADMM) for decomposing a signal into intrinsic mode functions.

Reference:
    Dragomiretskiy, K., & Zosso, D. (2014). Variational Mode Decomposition.
    IEEE Transactions on Signal Processing, 62(3), 531-544.
"""

import numpy as np
from typing import Tuple, Optional


class VMDDecomposer:
    """Variational Mode Decomposition algorithm implementation.

    Decomposes a signal into K intrinsic mode functions using spectral methods
    and alternating optimization.
    """

    def __init__(
        self,
        K: int = 3,
        alpha: float = 2000,
        tau: float = 0,
        tol: float = 1e-7,
        max_iter: int = 500,
    ) -> None:
        """Initialize VMD decomposer.

        Args:
            K: Number of modes to extract.
            alpha: Balancing parameter of the data-fidelity constraint.
            tau: Time-step of the dual ascent. If 0, automatically set.
            tol: Convergence tolerance.
            max_iter: Maximum number of ADMM iterations.
        """
        self.K = K
        self.alpha = alpha
        self.tau = tau
        self.tol = tol
        self.max_iter = max_iter
        self.modes = None
        self.omegas = None

    def decompose(self, signal: np.ndarray) -> np.ndarray:
        """Decompose signal into K intrinsic mode functions.

        Args:
            signal: Input signal as 1D array.

        Returns:
            Array of shape (K, len(signal)) containing the K modes.
        """
        signal = np.asarray(signal, dtype=np.float64)
        N = len(signal)

        # Compute the FFT of the signal
        signal_freq = np.fft.fft(signal)

        # Initialize modes and center frequencies
        modes = self._initialize_modes(signal, self.K)
        omegas = np.linspace(0, 0.5, self.K)

        # Initialize Lagrange multipliers and dual variables
        lambda_dual = np.zeros(N, dtype=np.complex128)

        # Set time step if not provided
        tau = self.tau if self.tau > 0 else 1.0 / (2 * self.K)

        # ADMM iterations
        for iteration in range(self.max_iter):
            modes_prev = modes.copy()

            # Update modes
            modes = self._update_modes(signal_freq, modes, omegas, self.alpha, tau)

            # Update center frequencies
            for k in range(self.K):
                mode_freq = np.fft.fft(modes[k])
                numerator = np.sum(np.arange(N) * np.abs(mode_freq) ** 2)
                denominator = np.sum(np.abs(mode_freq) ** 2)
                if denominator > 1e-10:
                    omegas[k] = numerator / denominator / N

            # Update Lagrange multipliers
            lambda_dual = lambda_dual + tau * self.alpha * (signal_freq - np.sum(np.fft.fft(modes, axis=1), axis=0))

            # Check convergence
            error = np.sum(np.abs(modes - modes_prev) ** 2) / np.sum(np.abs(modes_prev) ** 2)
            if error < self.tol:
                break

        self.modes = modes
        self.omegas = omegas
        return modes

    def _initialize_modes(self, signal: np.ndarray, K: int) -> np.ndarray:
        """Initialize modes using energy-based decomposition.

        Args:
            signal: Input signal.
            K: Number of modes.

        Returns:
            Initial modes of shape (K, len(signal)).
        """
        N = len(signal)
        signal_freq = np.fft.fft(signal)
        freqs = np.fft.fftfreq(N)

        # Sort by energy
        energy = np.abs(signal_freq) ** 2
        sorted_indices = np.argsort(energy)[::-1]

        modes = np.zeros((K, N), dtype=np.complex128)

        for k in range(K):
            # Create a Gaussian-windowed mode around dominant frequencies
            idx = sorted_indices[min(k, len(sorted_indices) - 1)]
            modes[k] = signal_freq.copy()

            # Apply Gaussian window around this frequency
            sigma = N / (K + 1)
            window = np.exp(-0.5 * ((np.arange(N) - idx) / sigma) ** 2)
            modes[k] = modes[k] * window

        # Convert to time domain
        return np.real(np.fft.ifft(modes, axis=1))

    def _update_modes(
        self,
        signal_freq: np.ndarray,
        modes: np.ndarray,
        omegas: np.ndarray,
        alpha: float,
        tau: float,
    ) -> np.ndarray:
        """Update modes using spectral optimization.

        Args:
            signal_freq: Frequency domain signal.
            modes: Current modes (time domain).
            omegas: Center frequencies.
            alpha: Data-fidelity weight.
            tau: Dual ascent step size.

        Returns:
            Updated modes in time domain.
        """
        N = len(signal_freq)
        K = len(modes)

        updated_modes = np.zeros_like(modes)

        for k in range(K):
            # Compute residual
            residual = signal_freq.copy()
            for j in range(K):
                if j != k:
                    residual = residual - np.fft.fft(modes[j], N)

            # Spectral update with Gaussian kernel around omega_k
            freqs = np.fft.fftfreq(N)
            sigma = 1.0 / (2 * np.pi)

            # Update in frequency domain
            mode_freq = (alpha * residual) / (alpha + sigma * (freqs - omegas[k]) ** 2 + 1e-10)

            # Convert to time domain
            updated_modes[k] = np.real(np.fft.ifft(mode_freq))

        return updated_modes

    def reconstruct(self, modes: Optional[np.ndarray] = None) -> np.ndarray:
        """Reconstruct signal from modes.

        Args:
            modes: Modes to reconstruct. If None, uses stored modes.

        Returns:
            Reconstructed signal.
        """
        if modes is None:
            if self.modes is None:
                raise ValueError("No modes available. Call decompose() first.")
            modes = self.modes

        return np.sum(modes, axis=0)

    def get_modes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get decomposed modes and their center frequencies.

        Returns:
            Tuple of (modes, center_frequencies).
        """
        if self.modes is None:
            raise ValueError("No modes available. Call decompose() first.")
        return self.modes, self.omegas
