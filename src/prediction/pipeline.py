"""End-to-end ST-KEDA prediction pipeline.

Combines VMD decomposition with topology-aware LSTM for accurate workload prediction.
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from ..vmd.decomposition import VMDDecomposer
from .cooperative_lstm import CooperativeLSTMPredictor
from ..utils.service_graph import ServiceGraph


class STPredictionPipeline:
    """Complete prediction pipeline for ST-KEDA.

    Performs spectral-temporal decomposition and per-mode forecasting with
    cooperative LSTM considering service topology.
    """

    def __init__(
        self,
        service_graph: ServiceGraph,
        vmd_K: int = 3,
        prediction_horizon: int = 20,
        vmd_config: Optional[Dict[str, Any]] = None,
        lstm_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize prediction pipeline.

        Args:
            service_graph: Service dependency graph.
            vmd_K: Number of VMD modes.
            prediction_horizon: Number of steps to predict ahead (20 x 15sec = 5min).
            vmd_config: VMD configuration (alpha, tau, tol, max_iter).
            lstm_config: LSTM model configuration.
        """
        self.service_graph = service_graph
        self.vmd_K = vmd_K
        self.prediction_horizon = prediction_horizon

        # VMD configuration
        self.vmd_config = vmd_config or {
            'alpha': 2000,
            'tau': 0,
            'tol': 1e-7,
            'max_iter': 500,
        }

        # LSTM configuration
        self.lstm_config = lstm_config or {
            'num_services': len(service_graph.services) if hasattr(service_graph, 'services') else 10,
            'input_dim': 3,
            'hidden_dim': 64,
            'num_layers': 2,
            'learning_rate': 1e-3,
            'batch_size': 32,
            'adjacency_matrix': service_graph.get_adjacency_matrix(),
        }

        # Initialize decomposer and predictors
        self.vmd_decomposer = VMDDecomposer(
            K=vmd_K,
            alpha=self.vmd_config['alpha'],
            tau=self.vmd_config['tau'],
            tol=self.vmd_config['tol'],
            max_iter=self.vmd_config['max_iter'],
        )

        self.lstm_predictor = CooperativeLSTMPredictor(self.lstm_config)

        # Store mode-specific predictors
        self.mode_predictors: Dict[int, CooperativeLSTMPredictor] = {}

        self.is_fitted = False

    def fit(
        self,
        historical_data: Dict[str, np.ndarray],
        epochs: int = 100,
    ) -> Dict[str, Any]:
        """Fit the pipeline on historical data.

        Args:
            historical_data: Dictionary with service metrics over time.
                Keys: service names, Values: time series arrays of shape (num_timesteps, num_features).
            epochs: Training epochs.

        Returns:
            Training results dictionary.
        """
        results = {}

        for service_name, timeseries in historical_data.items():
            # Decompose workload signal
            modes = self._decompose_workload(timeseries[:, 0])  # RPS column

            # Prepare training data for each mode
            for mode_idx, mode_signal in enumerate(modes):
                # Create sequences
                train_X, train_y = self._create_sequences(
                    mode_signal,
                    seq_length=20,
                    horizon=1
                )

                val_split = int(0.8 * len(train_X))
                train_data = {
                    'X': train_X[:val_split],
                    'y': train_y[:val_split],
                }
                val_data = {
                    'X': train_X[val_split:],
                    'y': train_y[val_split:],
                }

                # Train predictor for this mode
                if mode_idx not in self.mode_predictors:
                    self.mode_predictors[mode_idx] = CooperativeLSTMPredictor(
                        self.lstm_config
                    )

                history = self.mode_predictors[mode_idx].train(
                    train_data, val_data, epochs=epochs
                )

                results[f'{service_name}_mode_{mode_idx}'] = history

        self.is_fitted = True
        return results

    def predict(
        self,
        current_metrics: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Make predictions using the full pipeline.

        Args:
            current_metrics: Current metrics for each service.
                Keys: service names, Values: recent time series arrays.

        Returns:
            Dictionary of predictions for each service.
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before prediction. Call fit() first.")

        predictions = {}

        for service_name, current_data in current_metrics.items():
            # Decompose current workload
            modes = self._decompose_workload(current_data[:, 0])

            mode_predictions = []

            # Predict each mode separately
            for mode_idx, mode_signal in enumerate(modes):
                if mode_idx in self.mode_predictors:
                    # Prepare input sequence
                    input_seq = mode_signal[-20:].reshape(1, 20, 1)

                    mode_pred = self.mode_predictors[mode_idx].predict(
                        input_seq,
                        service_idx=self.service_graph.services.get(service_name, 0),
                        horizon=self.prediction_horizon
                    )
                    mode_predictions.append(mode_pred[0, :, 0])

            # Reconstruct prediction by summing mode predictions
            if mode_predictions:
                reconstructed = np.sum(mode_predictions, axis=0)
                predictions[service_name] = reconstructed
            else:
                # Fallback: use current level
                predictions[service_name] = np.full(self.prediction_horizon, current_data[-1, 0])

        return predictions

    def _decompose_workload(self, signal: np.ndarray) -> np.ndarray:
        """Decompose workload signal using VMD.

        Args:
            signal: Time series signal to decompose.

        Returns:
            Array of modes of shape (K, len(signal)).
        """
        # Ensure signal is 1D
        signal = signal.flatten()

        # Normalize signal
        signal_mean = np.mean(signal)
        signal_std = np.std(signal)
        if signal_std > 0:
            signal_normalized = (signal - signal_mean) / signal_std
        else:
            signal_normalized = signal

        # Decompose
        modes = self.vmd_decomposer.decompose(signal_normalized)

        # Denormalize modes
        return modes * signal_std

    def _predict_trend(self, trend_mode: np.ndarray) -> np.ndarray:
        """Predict trend component.

        Args:
            trend_mode: Low-frequency trend mode.

        Returns:
            Predicted trend values.
        """
        # Use simple linear extrapolation for trend
        if len(trend_mode) < 2:
            return np.full(self.prediction_horizon, trend_mode[-1])

        # Fit polynomial trend
        x = np.arange(len(trend_mode))
        coeffs = np.polyfit(x, trend_mode, 1)

        # Extend
        x_future = np.arange(len(trend_mode), len(trend_mode) + self.prediction_horizon)
        trend_pred = np.polyval(coeffs, x_future)

        return trend_pred

    def _predict_periodic(self, periodic_modes: List[np.ndarray]) -> np.ndarray:
        """Predict periodic components.

        Args:
            periodic_modes: List of periodic mode signals.

        Returns:
            Predicted periodic values.
        """
        predictions = np.zeros(self.prediction_horizon)

        for mode in periodic_modes:
            if len(mode) < 2:
                continue

            # FFT-based period detection
            fft = np.fft.fft(mode)
            freqs = np.fft.fftfreq(len(mode))

            # Find dominant frequency
            power = np.abs(fft) ** 2
            peak_freq = freqs[np.argmax(power[1:]) + 1]

            # Extrapolate using identified period
            if peak_freq != 0:
                period = int(1 / np.abs(peak_freq))
                mode_extended = np.tile(mode, (self.prediction_horizon // period + 2,))
                predictions += mode_extended[-self.prediction_horizon:]

        return predictions

    def _create_sequences(
        self,
        data: np.ndarray,
        seq_length: int = 20,
        horizon: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training.

        Args:
            data: Input time series.
            seq_length: Length of input sequences.
            horizon: Number of steps to predict.

        Returns:
            Tuple of (X, y) sequences.
        """
        X, y = [], []

        for i in range(len(data) - seq_length - horizon):
            X.append(data[i:i + seq_length])
            y.append(data[i + seq_length:i + seq_length + horizon])

        X = np.array(X).reshape(-1, seq_length, 1)
        y = np.array(y).reshape(-1, horizon)

        return X, y
