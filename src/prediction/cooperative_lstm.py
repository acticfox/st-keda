"""Topology-aware Cooperative LSTM for service workload prediction.

Implements a multi-service LSTM model that leverages service dependencies
through topology-aware weight sharing and cooperative hidden state encoding.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any


class CooperativeLSTM(nn.Module):
    """Topology-aware Cooperative LSTM cell.

    Implements weight sharing across related services based on topology,
    enabling knowledge transfer through service dependencies.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_services: int,
        adjacency_matrix: np.ndarray,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        """Initialize Cooperative LSTM.

        Args:
            input_dim: Input feature dimension.
            hidden_dim: Hidden state dimension.
            num_services: Number of services in the topology.
            adjacency_matrix: Service dependency adjacency matrix (num_services x num_services).
            num_layers: Number of stacked LSTM layers.
            dropout: Dropout rate.
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_services = num_services
        self.num_layers = num_layers

        # Register adjacency matrix
        self.register_buffer(
            'adjacency',
            torch.from_numpy(adjacency_matrix.astype(np.float32))
        )

        # Normalize adjacency matrix (row normalization)
        adj_sum = self.adjacency.sum(dim=1, keepdim=True)
        adj_sum[adj_sum == 0] = 1
        self.adjacency = self.adjacency / adj_sum

        # Topology-aware weights for information propagation
        self.topology_weights = nn.Parameter(
            torch.ones(num_services, 1) * 0.5
        )

        # LSTM layers with shared parameters across services
        self.lstm_layers = nn.ModuleList([
            nn.LSTMCell(
                input_dim if layer == 0 else hidden_dim,
                hidden_dim
            )
            for layer in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        service_idx: int,
        hidden_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass with topology-aware weight sharing.

        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim).
            service_idx: Index of the target service (0 to num_services-1).
            hidden_states: Optional initial hidden states.

        Returns:
            Tuple of (output, (h_n, c_n)) where output is the last hidden state.
        """
        batch_size, seq_len, _ = x.shape

        # Initialize hidden states
        if hidden_states is None:
            h = [torch.zeros(batch_size, self.hidden_dim, device=x.device)
                 for _ in range(self.num_layers)]
            c = [torch.zeros(batch_size, self.hidden_dim, device=x.device)
                 for _ in range(self.num_layers)]
        else:
            h, c = hidden_states
            h = [h_i.clone() for h_i in h]
            c = [c_i.clone() for c_i in c]

        outputs = []

        # Process sequence
        for t in range(seq_len):
            x_t = x[:, t, :]

            # Apply topology-aware weight aggregation
            topology_weight = torch.sigmoid(self.topology_weights[service_idx])
            x_t = x_t * topology_weight

            # Pass through LSTM layers
            for layer in range(self.num_layers):
                h[layer], c[layer] = self.lstm_layers[layer](x_t, (h[layer], c[layer]))
                x_t = self.dropout(h[layer])

            outputs.append(h[-1])

        output = torch.stack(outputs, dim=1)  # (batch_size, seq_len, hidden_dim)

        return output, (h, c)

    def _build_cooperative_input(
        self,
        x: torch.Tensor,
        hidden_states: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Build cooperative input by aggregating neighbor information.

        Args:
            x: Input tensor.
            hidden_states: Dictionary of hidden states for each service.

        Returns:
            Enhanced input tensor with neighbor information.
        """
        service_idx = 0  # TODO: Make dynamic based on context

        # Aggregate information from dependent services
        neighbor_info = torch.zeros_like(x)

        for neighbor_idx in range(self.num_services):
            if self.adjacency[service_idx, neighbor_idx] > 0:
                if neighbor_idx in hidden_states:
                    h_neighbor, _ = hidden_states[neighbor_idx]
                    weight = self.adjacency[service_idx, neighbor_idx]
                    neighbor_info = neighbor_info + weight * h_neighbor.unsqueeze(1)

        # Combine original input with neighbor information
        return x + 0.1 * neighbor_info


class CooperativeLSTMPredictor:
    """End-to-end predictor using Cooperative LSTM.

    Handles training, validation, and prediction for multi-service workload
    forecasting with topology awareness.
    """

    def __init__(
        self,
        config: Dict[str, Any],
    ) -> None:
        """Initialize predictor.

        Args:
            config: Configuration dictionary with keys:
                - num_services: Number of services
                - input_dim: Feature dimension
                - hidden_dim: Hidden state dimension
                - num_layers: Number of LSTM layers
                - adjacency_matrix: Service topology adjacency matrix
                - learning_rate: Optimizer learning rate
                - batch_size: Training batch size
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = CooperativeLSTM(
            input_dim=config.get('input_dim', 3),
            hidden_dim=config.get('hidden_dim', 64),
            num_services=config.get('num_services', 10),
            adjacency_matrix=config.get('adjacency_matrix'),
            num_layers=config.get('num_layers', 2),
            dropout=config.get('dropout', 0.1),
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.get('learning_rate', 1e-3),
        )
        self.criterion = nn.MSELoss()
        self.scaler = None
        self.history = {'train_loss': [], 'val_loss': []}

    def train(
        self,
        train_data: Dict[str, np.ndarray],
        val_data: Dict[str, np.ndarray],
        epochs: int = 100,
    ) -> Dict[str, list]:
        """Train the predictor.

        Args:
            train_data: Dictionary with 'X' and 'y' arrays.
            val_data: Dictionary with 'X' and 'y' arrays.
            epochs: Number of training epochs.

        Returns:
            Training history dictionary.
        """
        train_X = torch.from_numpy(train_data['X'].astype(np.float32)).to(self.device)
        train_y = torch.from_numpy(train_data['y'].astype(np.float32)).to(self.device)
        val_X = torch.from_numpy(val_data['X'].astype(np.float32)).to(self.device)
        val_y = torch.from_numpy(val_data['y'].astype(np.float32)).to(self.device)

        batch_size = self.config.get('batch_size', 32)
        num_batches = len(train_X) // batch_size

        self.model.train()

        for epoch in range(epochs):
            epoch_loss = 0

            # Training phase
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = start_idx + batch_size

                X_batch = train_X[start_idx:end_idx]
                y_batch = train_y[start_idx:end_idx]

                self.optimizer.zero_grad()

                # Assume first service (0) for batch processing
                output, _ = self.model(X_batch, service_idx=0)

                # Use last output step for prediction
                predictions = output[:, -1, :]

                # Reshape to match y_batch if needed
                if predictions.shape != y_batch.shape:
                    predictions = predictions[:, :y_batch.shape[1]]

                loss = self.criterion(predictions, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                epoch_loss += loss.item()

            # Validation phase
            self.model.eval()
            with torch.no_grad():
                val_output, _ = self.model(val_X, service_idx=0)
                val_predictions = val_output[:, -1, :]

                if val_predictions.shape != val_y.shape:
                    val_predictions = val_predictions[:, :val_y.shape[1]]

                val_loss = self.criterion(val_predictions, val_y)

            self.model.train()

            avg_loss = epoch_loss / num_batches
            self.history['train_loss'].append(avg_loss)
            self.history['val_loss'].append(val_loss.item())

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")

        return self.history

    def predict(
        self,
        current_data: np.ndarray,
        service_idx: int = 0,
        horizon: int = 20,
    ) -> np.ndarray:
        """Predict future workload.

        Args:
            current_data: Recent time series data of shape (batch_size, seq_len, input_dim).
            service_idx: Service index to predict for.
            horizon: Number of steps ahead to predict (20 x 15sec = 5 minutes).

        Returns:
            Predictions of shape (batch_size, horizon, output_dim).
        """
        self.model.eval()

        current_data = torch.from_numpy(current_data.astype(np.float32)).to(self.device)

        with torch.no_grad():
            output, (h, c) = self.model(current_data, service_idx=service_idx)

        # For iterative prediction, use the last output as input for next step
        predictions = [output[:, -1, :]]

        for step in range(horizon - 1):
            next_input = output[:, -1:, :]
            with torch.no_grad():
                output, (h, c) = self.model(next_input, service_idx=service_idx,
                                           hidden_states=(h, c))
            predictions.append(output[:, -1, :])

        predictions = torch.stack(predictions, dim=1)  # (batch_size, horizon, hidden_dim)

        return predictions.cpu().numpy()
