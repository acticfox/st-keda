"""Prometheus/Grafana integration for cost observability.

Exports cost metrics to Prometheus for visualization and alerting.
"""

from typing import Dict, Any
from prometheus_client import Counter, Gauge, Histogram, start_http_server
import time


class CostObservabilityExporter:
    """Exporter for cost metrics to Prometheus.

    Provides metrics for monitoring service costs, per-request attribution,
    and forecasts for visualization in Grafana.
    """

    def __init__(self, namespace: str = 'stkeda') -> None:
        """Initialize cost observability exporter.

        Args:
            namespace: Prometheus metric namespace.
        """
        self.namespace = namespace

        # Gauge: Current service cost per hour (USD)
        self.service_cost_per_hour = Gauge(
            f'{namespace}_service_cost_per_hour',
            'Current hourly cost per service in USD',
            labelnames=['service_name'],
        )

        # Gauge: Cost per request (USD)
        self.cost_per_request = Gauge(
            f'{namespace}_cost_per_request',
            'Cost per request in USD',
            labelnames=['service_name'],
        )

        # Gauge: Monthly cost forecast (USD)
        self.monthly_forecast = Gauge(
            f'{namespace}_monthly_forecast',
            'Forecasted monthly cost in USD',
        )

        # Counter: Total cost accumulated (USD)
        self.total_cost_accumulated = Counter(
            f'{namespace}_total_cost_accumulated_usd',
            'Total accumulated cost in USD',
        )

        # Gauge: Scaling decision cost (USD/hour impact)
        self.scaling_decision_cost = Gauge(
            f'{namespace}_scaling_decision_cost_impact',
            'Cost impact of scaling decision (USD/hour)',
            labelnames=['service_name', 'decision_type'],
        )

        # Gauge: Replica count per service
        self.replica_count = Gauge(
            f'{namespace}_replica_count',
            'Current replica count per service',
            labelnames=['service_name'],
        )

        # Histogram: Cost per request distribution
        self.cost_per_request_histogram = Histogram(
            f'{namespace}_cost_per_request_distribution',
            'Distribution of cost per request',
            buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1),
        )

    def record_service_cost(
        self,
        service_name: str,
        cost_per_hour: float,
        replicas: int,
    ) -> None:
        """Record cost for a service.

        Args:
            service_name: Service identifier.
            cost_per_hour: Hourly cost in USD.
            replicas: Number of replicas.
        """
        self.service_cost_per_hour.labels(service_name=service_name).set(cost_per_hour)
        self.replica_count.labels(service_name=service_name).set(replicas)

    def record_cost_per_request(
        self,
        service_name: str,
        cost_per_request: float,
    ) -> None:
        """Record per-request cost.

        Args:
            service_name: Service identifier.
            cost_per_request: Cost per request in USD.
        """
        self.cost_per_request.labels(service_name=service_name).set(cost_per_request)
        self.cost_per_request_histogram.observe(cost_per_request)

    def record_monthly_forecast(self, forecast_usd: float) -> None:
        """Record monthly cost forecast.

        Args:
            forecast_usd: Forecasted monthly cost in USD.
        """
        self.monthly_forecast.set(forecast_usd)

    def record_scaling_decision(
        self,
        service_name: str,
        decision_type: str,
        cost_impact: float,
    ) -> None:
        """Record cost impact of scaling decision.

        Args:
            service_name: Service identifier.
            decision_type: Type of decision ('scale_up', 'scale_down', 'no_change').
            cost_impact: Cost impact in USD/hour.
        """
        self.scaling_decision_cost.labels(
            service_name=service_name,
            decision_type=decision_type,
        ).set(cost_impact)

    def accumulate_cost(self, cost_usd: float) -> None:
        """Accumulate total cost.

        Args:
            cost_usd: Cost amount in USD.
        """
        self.total_cost_accumulated.inc(cost_usd)

    def export_metrics(self, metrics_dict: Dict[str, Any]) -> None:
        """Export metrics from attribution engine output.

        Args:
            metrics_dict: Output from CostAttributionEngine.get_cost_dashboard_metrics().
        """
        # Record per-service metrics
        for service_name, service_metrics in metrics_dict.get('services', {}).items():
            self.record_service_cost(
                service_name,
                service_metrics['cost_per_hour'],
                service_metrics['replicas'],
            )
            self.record_cost_per_request(
                service_name,
                service_metrics['cost_per_request'],
            )

        # Record total metrics
        totals = metrics_dict.get('totals', {})
        self.accumulate_cost(totals.get('cost_per_hour', 0) / 3600)  # Convert to per-second


def start_metrics_server(port: int = 9090) -> None:
    """Start Prometheus metrics HTTP server.

    Args:
        port: Port to expose metrics on.
    """
    print(f"Starting Prometheus metrics server on port {port}")
    start_http_server(port)
