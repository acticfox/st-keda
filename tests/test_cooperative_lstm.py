"""Unit tests for Cooperative LSTM."""

import unittest
import numpy as np
import torch
from src.prediction.cooperative_lstm import CooperativeLSTM, CooperativeLSTMPredictor


class TestCooperativeLSTM(unittest.TestCase):
    """Test cases for Cooperative LSTM module."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.num_services = 5
        self.input_dim = 3
        self.hidden_dim = 32
        self.batch_size = 4
        self.seq_len = 20

        # Create simple adjacency matrix
        self.adjacency = np.eye(self.num_services, dtype=np.float32)
        self.adjacency += np.diag(np.ones(self.num_services - 1), 1) * 0.5

        self.lstm = CooperativeLSTM(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_services=self.num_services,
            adjacency_matrix=self.adjacency,
            num_layers=2,
            dropout=0.1,
        )

    def test_forward_pass(self) -> None:
        """Test forward pass through LSTM."""
        x = torch.randn(self.batch_size, self.seq_len, self.input_dim)

        output, (h, c) = self.lstm(x, service_idx=0)

        # Check output shape
        self.assertEqual(output.shape, (self.batch_size, self.seq_len, self.hidden_dim))

        # Check hidden/cell state shapes
        self.assertEqual(len(h), 2)  # 2 layers
        self.assertEqual(len(c), 2)
        self.assertEqual(h[0].shape, (self.batch_size, self.hidden_dim))
        self.assertEqual(c[0].shape, (self.batch_size, self.hidden_dim))

    def test_topology_awareness(self) -> None:
        """Test that topology weights are applied."""
        x = torch.randn(self.batch_size, self.seq_len, self.input_dim)

        # Forward pass should use topology_weights
        output, _ = self.lstm(x, service_idx=0)

        # Should produce non-zero output
        self.assertTrue(torch.any(output != 0))

    def test_different_service_indices(self) -> None:
        """Test forward pass with different service indices."""
        x = torch.randn(self.batch_size, self.seq_len, self.input_dim)

        output1, _ = self.lstm(x, service_idx=0)
        output2, _ = self.lstm(x, service_idx=2)

        # Outputs may differ due to different topology weights
        # At least check they're both valid
        self.assertEqual(output1.shape, output2.shape)


class TestCooperativeLSTMPredictor(unittest.TestCase):
    """Test cases for Cooperative LSTM Predictor."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.num_services = 3
        self.config = {
            'num_services': self.num_services,
            'input_dim': 3,
            'hidden_dim': 32,
            'num_layers': 1,
            'learning_rate': 0.001,
            'batch_size': 8,
            'adjacency_matrix': np.eye(self.num_services, dtype=np.float32),
            'dropout': 0.1,
        }

        self.predictor = CooperativeLSTMPredictor(self.config)

    def test_training(self) -> None:
        """Test model training."""
        # Create dummy training data
        train_X = np.random.randn(100, 20, 3).astype(np.float32)
        train_y = np.random.randn(100, 3).astype(np.float32)
        val_X = np.random.randn(20, 20, 3).astype(np.float32)
        val_y = np.random.randn(20, 3).astype(np.float32)

        train_data = {'X': train_X, 'y': train_y}
        val_data = {'X': val_X, 'y': val_y}

        history = self.predictor.train(train_data, val_data, epochs=5)

        # Check history
        self.assertIn('train_loss', history)
        self.assertIn('val_loss', history)
        self.assertEqual(len(history['train_loss']), 5)

        # Loss should be positive
        self.assertTrue(all(loss > 0 for loss in history['train_loss']))

    def test_prediction(self) -> None:
        """Test making predictions."""
        # Create dummy data for prediction
        current_data = np.random.randn(1, 20, 3).astype(np.float32)

        # Train first
        train_X = np.random.randn(50, 20, 3).astype(np.float32)
        train_y = np.random.randn(50, 3).astype(np.float32)
        val_X = np.random.randn(10, 20, 3).astype(np.float32)
        val_y = np.random.randn(10, 3).astype(np.float32)

        self.predictor.train(
            {'X': train_X, 'y': train_y},
            {'X': val_X, 'y': val_y},
            epochs=3,
        )

        # Predict
        predictions = self.predictor.predict(current_data, service_idx=0, horizon=10)

        # Check shape (batch_size, horizon, output_dim)
        self.assertEqual(predictions.shape[0], 1)
        self.assertEqual(predictions.shape[1], 10)
        self.assertTrue(predictions.shape[2] > 0)


if __name__ == '__main__':
    unittest.main()
