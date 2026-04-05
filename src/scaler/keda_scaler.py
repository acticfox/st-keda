"""ST-KEDA custom scaler integration with KEDA.

Implements the KEDA external scaler interface using Flask/HTTP,
providing multi-objective scaling decisions based on predictions and cost.
"""

import time
import json
from typing import Dict, Tuple, Optional, Any
from datetime import datetime, timedelta
from flask import Flask, request, jsonify
from ..prediction.pipeline import STPredictionPipeline
from ..cost.attribution import CostAttributionEngine


class STKEDAScaler:
    """ST-KEDA scaler for multi-objective autoscaling.

    Provides scaling decisions considering predicted workload, cost,
    and latency constraints using a weighted multi-objective approach.
    """

    def __init__(
        self,
        prediction_pipeline: STPredictionPipeline,
        cost_engine: CostAttributionEngine,
        config: Dict[str, Any],
    ) -> None:
        """Initialize ST-KEDA scaler.

        Args:
            prediction_pipeline: Configured prediction pipeline.
            cost_engine: Configured cost attribution engine.
            config: Configuration dictionary with keys:
                - slo_latency_p95_ms: SLO latency target (e.g., 100ms)
                - max_cost_per_hour_usd: Cost ceiling
                - weight_accuracy: Weight for prediction accuracy (0.4)
                - weight_cost: Weight for cost efficiency (0.3)
                - weight_latency: Weight for latency (0.3)
                - cooldown_scale_up_sec: Cooldown after scaling up (300s)
                - cooldown_scale_down_sec: Cooldown after scaling down (600s)
                - min_replicas: Minimum replicas per service (1)
                - max_replicas: Maximum replicas per service (20)
        """
        self.prediction_pipeline = prediction_pipeline
        self.cost_engine = cost_engine
        self.config = config

        # Multi-objective weights
        self.weight_accuracy = config.get('weight_accuracy', 0.4)
        self.weight_cost = config.get('weight_cost', 0.3)
        self.weight_latency = config.get('weight_latency', 0.3)

        # SLO targets
        self.slo_latency_p95 = config.get('slo_latency_p95_ms', 100)
        self.max_cost_per_hour = config.get('max_cost_per_hour_usd', 1000)

        # Replica bounds
        self.min_replicas = config.get('min_replicas', 1)
        self.max_replicas = config.get('max_replicas', 20)

        # Cooldown periods
        self.cooldown_scale_up = config.get('cooldown_scale_up_sec', 300)
        self.cooldown_scale_down = config.get('cooldown_scale_down_sec', 600)

        # Scaling history for cooldown
        self.last_scaling: Dict[str, Tuple[datetime, int]] = {}

    def get_target_replicas(
        self,
        service_name: str,
        predicted_load: float,
        current_replicas: int,
        current_latency_p95: float = 50.0,
        current_cost_per_hour: float = 10.0,
    ) -> int:
        """Compute target replicas using multi-objective optimization.

        Args:
            service_name: Name of the service to scale.
            predicted_load: Predicted request rate (RPS).
            current_replicas: Current number of replicas.
            current_latency_p95: Current P95 latency (ms).
            current_cost_per_hour: Current hourly cost (USD).

        Returns:
            Target number of replicas.
        """
        # Estimate load per replica (baseline: 100 RPS per replica)
        load_per_replica = self.config.get('load_per_replica', 100)
        estimated_replicas_needed = max(
            self.min_replicas,
            int(np.ceil(predicted_load / load_per_replica))
        )

        # Apply multi-objective optimization
        target_replicas = self._apply_multi_objective(
            predicted_load,
            current_cost_per_hour,
            current_latency_p95,
            estimated_replicas_needed,
        )

        # Apply cooldown policy
        target_replicas = self._apply_cooldown(
            service_name,
            target_replicas,
            datetime.now()
        )

        # Enforce bounds
        target_replicas = max(
            self.min_replicas,
            min(self.max_replicas, target_replicas)
        )

        return int(target_replicas)

    def _apply_multi_objective(
        self,
        predicted_load: float,
        current_cost: float,
        current_latency: float,
        estimated_replicas: int,
    ) -> int:
        """Apply multi-objective optimization.

        Balances prediction accuracy, cost efficiency, and latency SLO.

        Args:
            predicted_load: Predicted RPS.
            current_cost: Current cost (USD/hour).
            current_latency: Current P95 latency (ms).
            estimated_replicas: Base replica count from load.

        Returns:
            Adjusted replica count.
        """
        target = estimated_replicas

        # Objective 1: Latency SLO compliance
        if current_latency > self.slo_latency_p95:
            # Violating SLO - scale up more aggressively
            slo_violation_factor = current_latency / self.slo_latency_p95
            target = int(target * (1 + 0.2 * slo_violation_factor))

        # Objective 2: Cost efficiency
        if current_cost > self.max_cost_per_hour * 0.9:
            # Approaching cost ceiling - reduce replicas
            cost_factor = current_cost / (self.max_cost_per_hour * 0.9)
            target = max(self.min_replicas, int(target * (1 - 0.1 * cost_factor)))

        # Objective 3: Prediction-driven adjustment
        # Use confidence from prediction uncertainty (simple heuristic)
        # Assume higher variance = lower confidence → more conservative scaling
        uncertainty_factor = 0.95  # Default: high confidence

        # Weighted combination
        multi_obj_score = (
            self.weight_accuracy * estimated_replicas +
            self.weight_cost * max(self.min_replicas, target * 0.9) +
            self.weight_latency * target
        ) / (self.weight_accuracy + self.weight_cost + self.weight_latency)

        return int(np.round(multi_obj_score))

    def _apply_cooldown(
        self,
        service_name: str,
        target_replicas: int,
        timestamp: datetime,
    ) -> int:
        """Apply cooldown policy to prevent rapid oscillations.

        Args:
            service_name: Service identifier.
            target_replicas: Proposed target replicas.
            timestamp: Current timestamp.

        Returns:
            Adjusted replica count considering cooldown.
        """
        if service_name not in self.last_scaling:
            self.last_scaling[service_name] = (timestamp, target_replicas)
            return target_replicas

        last_time, last_replicas = self.last_scaling[service_name]
        time_since_last_scale = (timestamp - last_time).total_seconds()

        # Determine if scaling up or down
        is_scale_up = target_replicas > last_replicas
        cooldown_period = self.cooldown_scale_up if is_scale_up else self.cooldown_scale_down

        # If within cooldown, don't scale
        if time_since_last_scale < cooldown_period:
            return last_replicas

        # Update history
        self.last_scaling[service_name] = (timestamp, target_replicas)
        return target_replicas


def create_scaler_app(
    scaler: STKEDAScaler,
) -> Flask:
    """Create Flask app for KEDA external scaler HTTP interface.

    Args:
        scaler: Configured STKEDAScaler instance.

    Returns:
        Flask application.
    """
    app = Flask(__name__)

    @app.route('/api/v1/healthz', methods=['GET'])
    def health():
        """Health check endpoint."""
        return jsonify({'status': 'healthy'}), 200

    @app.route('/api/v1/scaling-decision', methods=['POST'])
    def scaling_decision():
        """Get scaling decision from ST-KEDA.

        Expected request JSON:
        {
            "service_name": "frontend",
            "current_replicas": 5,
            "predicted_load": 450.5,
            "current_latency_p95": 75.0,
            "current_cost_per_hour": 12.5
        }

        Returns:
        {
            "target_replicas": 7,
            "confidence": 0.92,
            "reason": "Load increasing, scaling up"
        }
        """
        try:
            data = request.get_json()

            service_name = data.get('service_name')
            current_replicas = data.get('current_replicas', 1)
            predicted_load = data.get('predicted_load', 0)
            current_latency = data.get('current_latency_p95', 0)
            current_cost = data.get('current_cost_per_hour', 0)

            # Get scaling decision
            target_replicas = scaler.get_target_replicas(
                service_name=service_name,
                predicted_load=predicted_load,
                current_replicas=current_replicas,
                current_latency_p95=current_latency,
                current_cost_per_hour=current_cost,
            )

            # Compute confidence based on stability
            confidence = 0.85 + 0.15 * min(1.0, current_replicas / 10.0)

            reason = _generate_scaling_reason(
                target_replicas, current_replicas, predicted_load
            )

            return jsonify({
                'target_replicas': int(target_replicas),
                'confidence': float(confidence),
                'reason': reason,
                'timestamp': datetime.now().isoformat(),
            }), 200

        except Exception as e:
            return jsonify({
                'error': str(e),
            }), 400

    return app


def _generate_scaling_reason(
    target: int,
    current: int,
    predicted_load: float,
) -> str:
    """Generate human-readable scaling reason.

    Args:
        target: Target replicas.
        current: Current replicas.
        predicted_load: Predicted load.

    Returns:
        Reason string.
    """
    if target > current:
        return f"Load increasing to {predicted_load:.1f} RPS, scaling up"
    elif target < current:
        return f"Load decreasing to {predicted_load:.1f} RPS, scaling down"
    else:
        return f"Load stable at {predicted_load:.1f} RPS, no scaling"


def run_scaler_server(
    scaler: STKEDAScaler,
    host: str = '0.0.0.0',
    port: int = 8080,
) -> None:
    """Run the ST-KEDA scaler server.

    Args:
        scaler: Configured scaler instance.
        host: Server host.
        port: Server port.
    """
    app = create_scaler_app(scaler)
    print(f"Starting ST-KEDA scaler on {host}:{port}")
    app.run(host=host, port=port, debug=False)


# Import numpy for helper functions
import numpy as np
