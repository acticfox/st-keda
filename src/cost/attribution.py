"""Cost attribution engine for multi-cloud environments.

Calculates per-service costs, request-level attribution, and cost forecasting
for AWS and other cloud providers.
"""

from typing import Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import numpy as np


class CostAttributionEngine:
    """Engine for calculating and attributing cloud costs to services.

    Supports multiple cloud providers (AWS primary) and calculates:
    - Per-service hourly cost
    - Cost per request
    - Monthly cost forecasts
    - Cost dashboards for observability
    """

    def __init__(
        self,
        cloud_provider: str = 'aws',
        pricing_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize cost attribution engine.

        Args:
            cloud_provider: Cloud provider ('aws', 'gcp', 'azure').
            pricing_config: Custom pricing configuration.
        """
        self.cloud_provider = cloud_provider
        self.pricing_config = pricing_config or self._get_default_pricing(cloud_provider)

    def _get_default_pricing(self, provider: str) -> Dict[str, Any]:
        """Get default pricing for a cloud provider.

        Args:
            provider: Cloud provider name.

        Returns:
            Pricing configuration dictionary.
        """
        if provider == 'aws':
            return {
                'ec2_on_demand_per_hour': 0.0928,  # t3.medium on-demand
                'memory_per_gb_per_hour': 0.0116,
                'cpu_per_vcpu_per_hour': 0.0464,
                'network_per_gb': 0.02,
                'storage_per_gb_per_month': 0.023,
                'request_per_million': 0.40,  # For ALB
            }
        elif provider == 'gcp':
            return {
                'compute_per_hour': 0.0475,
                'memory_per_gb_per_hour': 0.0119,
                'network_per_gb': 0.12,
                'request_per_million': 0.60,
            }
        else:
            return {
                'instance_per_hour': 0.096,
                'memory_per_gb_per_hour': 0.012,
            }

    def calculate_service_cost(
        self,
        service_name: str,
        replicas: int,
        utilization: float,
        node_cost_per_hour: float = None,
    ) -> float:
        """Calculate hourly cost for a service.

        Args:
            service_name: Service identifier.
            replicas: Number of replicas.
            utilization: Average CPU utilization (0-1).
            node_cost_per_hour: Cost per replica instance per hour.

        Returns:
            Hourly cost in USD.
        """
        if node_cost_per_hour is None:
            node_cost_per_hour = self.pricing_config.get('ec2_on_demand_per_hour', 0.0928)

        # Base instance cost
        instance_cost = replicas * node_cost_per_hour

        # Utilization-based cost (accounts for actual CPU used)
        utilization_factor = 0.7 + 0.3 * utilization  # Minimum 70% baseline

        total_cost = instance_cost * utilization_factor

        # Add request processing cost (0.5% of instance cost as proxy)
        processing_cost = total_cost * 0.005

        return total_cost + processing_cost

    def calculate_cost_per_request(
        self,
        service_cost: float,
        request_count: int,
    ) -> float:
        """Calculate cost attributed to each request.

        Args:
            service_cost: Total service cost (USD/hour).
            request_count: Number of requests in the period.

        Returns:
            Cost per request in USD.
        """
        if request_count == 0:
            return 0.0

        # Convert hourly cost to per-request cost
        # Assumes request_count is for the observation period
        requests_per_hour = request_count * 3600  # Assuming 1-second period

        return service_cost / requests_per_hour

    def get_cost_dashboard_metrics(
        self,
        all_services_data: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Get metrics for cost dashboard (Grafana integration).

        Args:
            all_services_data: Dictionary mapping service names to their metrics:
                {
                    'frontend': {
                        'replicas': 5,
                        'utilization': 0.65,
                        'requests': 5000,
                        'node_cost_per_hour': 0.0928,
                    },
                    ...
                }

        Returns:
            Dashboard metrics dictionary.
        """
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'services': {},
            'totals': {
                'cost_per_hour': 0.0,
                'cost_per_request': 0.0,
                'total_requests': 0,
                'total_replicas': 0,
            }
        }

        total_cost = 0.0
        total_requests = 0
        total_replicas = 0

        for service_name, data in all_services_data.items():
            replicas = data.get('replicas', 1)
            utilization = data.get('utilization', 0.5)
            requests = data.get('requests', 0)
            node_cost = data.get('node_cost_per_hour')

            service_cost = self.calculate_service_cost(
                service_name, replicas, utilization, node_cost
            )
            cost_per_req = self.calculate_cost_per_request(service_cost, requests)

            metrics['services'][service_name] = {
                'cost_per_hour': round(service_cost, 4),
                'cost_per_request': round(cost_per_req, 8),
                'replicas': replicas,
                'utilization': round(utilization, 2),
                'requests': requests,
            }

            total_cost += service_cost
            total_requests += requests
            total_replicas += replicas

        metrics['totals']['cost_per_hour'] = round(total_cost, 2)
        metrics['totals']['cost_per_request'] = round(
            total_cost / total_requests if total_requests > 0 else 0, 8
        )
        metrics['totals']['total_requests'] = total_requests
        metrics['totals']['total_replicas'] = total_replicas

        return metrics

    def forecast_monthly_cost(
        self,
        current_hourly_rate: float,
        days_remaining: int = 30,
    ) -> Dict[str, float]:
        """Forecast monthly cost based on current rate.

        Args:
            current_hourly_rate: Current hourly cost (USD/hour).
            days_remaining: Days remaining in current month (default 30).

        Returns:
            Cost forecast dictionary.
        """
        hours_remaining = days_remaining * 24

        # Assume 5% daily growth (typical SaaS pattern)
        growth_rate = 0.05

        # Compound daily growth
        daily_costs = []
        daily_cost = current_hourly_rate * 24

        for day in range(days_remaining):
            daily_costs.append(daily_cost)
            daily_cost *= (1 + growth_rate)

        total_monthly_forecast = sum(daily_costs)

        # Conservative estimate (20% buffer)
        conservative_forecast = total_monthly_forecast * 1.2

        return {
            'current_hourly_rate': round(current_hourly_rate, 2),
            'current_daily_rate': round(current_hourly_rate * 24, 2),
            'forecast_monthly': round(total_monthly_forecast, 2),
            'forecast_monthly_conservative': round(conservative_forecast, 2),
            'days_remaining': days_remaining,
        }

    def optimize_cost(
        self,
        service_metrics: Dict[str, Any],
        target_cost_per_hour: float,
    ) -> Dict[str, int]:
        """Optimize replica counts to meet cost target.

        Args:
            service_metrics: Metrics for each service.
            target_cost_per_hour: Target hourly cost in USD.

        Returns:
            Optimized replica counts per service.
        """
        optimized = {}

        # Simple greedy optimization: reduce replicas until target met
        total_cost = sum(
            self.calculate_service_cost(
                svc, data.get('replicas', 1), data.get('utilization', 0.5)
            )
            for svc, data in service_metrics.items()
        )

        cost_reduction_needed = max(0, total_cost - target_cost_per_hour)

        for service_name, data in service_metrics.items():
            replicas = data.get('replicas', 1)
            utilization = data.get('utilization', 0.5)

            # Calculate cost savings per replica reduction
            current_cost = self.calculate_service_cost(service_name, replicas, utilization)

            if replicas > 1:
                reduced_cost = self.calculate_service_cost(
                    service_name, replicas - 1, utilization
                )
                savings = current_cost - reduced_cost

                # Greedily reduce replicas if cost savings useful
                if savings > 0 and cost_reduction_needed > 0:
                    optimized[service_name] = max(1, replicas - 1)
                    cost_reduction_needed -= savings
                else:
                    optimized[service_name] = replicas
            else:
                optimized[service_name] = 1

        return optimized
