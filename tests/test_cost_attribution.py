"""Unit tests for cost attribution engine."""

import unittest
from src.cost.attribution import CostAttributionEngine


class TestCostAttributionEngine(unittest.TestCase):
    """Test cases for cost attribution."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.engine = CostAttributionEngine(cloud_provider='aws')

    def test_calculate_service_cost(self) -> None:
        """Test service cost calculation."""
        cost = self.engine.calculate_service_cost(
            service_name='frontend',
            replicas=5,
            utilization=0.6,
            node_cost_per_hour=0.0928,
        )

        # Cost should be positive
        self.assertGreater(cost, 0)

        # Cost should scale with replicas
        cost_double = self.engine.calculate_service_cost(
            service_name='frontend',
            replicas=10,
            utilization=0.6,
            node_cost_per_hour=0.0928,
        )
        self.assertGreater(cost_double, cost)

    def test_cost_per_request(self) -> None:
        """Test per-request cost calculation."""
        service_cost = 10.0  # USD/hour
        request_count = 1000

        cost_per_req = self.engine.calculate_cost_per_request(service_cost, request_count)

        # Cost per request should be positive
        self.assertGreater(cost_per_req, 0)

        # Higher request count should reduce per-request cost
        cost_per_req_more = self.engine.calculate_cost_per_request(service_cost, 2000)
        self.assertLess(cost_per_req_more, cost_per_req)

    def test_cost_per_request_zero_requests(self) -> None:
        """Test cost per request with zero requests."""
        cost_per_req = self.engine.calculate_cost_per_request(10.0, 0)
        self.assertEqual(cost_per_req, 0.0)

    def test_dashboard_metrics(self) -> None:
        """Test dashboard metrics generation."""
        metrics = {
            'frontend': {
                'replicas': 5,
                'utilization': 0.65,
                'requests': 5000,
            },
            'backend': {
                'replicas': 3,
                'utilization': 0.45,
                'requests': 3000,
            },
        }

        dashboard = self.engine.get_cost_dashboard_metrics(metrics)

        # Check structure
        self.assertIn('timestamp', dashboard)
        self.assertIn('services', dashboard)
        self.assertIn('totals', dashboard)

        # Check services
        self.assertIn('frontend', dashboard['services'])
        self.assertIn('backend', dashboard['services'])

        # Check totals
        totals = dashboard['totals']
        self.assertGreater(totals['cost_per_hour'], 0)
        self.assertGreater(totals['total_requests'], 0)
        self.assertEqual(totals['total_replicas'], 8)

    def test_monthly_forecast(self) -> None:
        """Test monthly cost forecasting."""
        forecast = self.engine.forecast_monthly_cost(
            current_hourly_rate=100.0,
            days_remaining=30,
        )

        # Check structure
        self.assertIn('current_hourly_rate', forecast)
        self.assertIn('forecast_monthly', forecast)
        self.assertIn('forecast_monthly_conservative', forecast)

        # Forecast should be larger than conservative
        self.assertGreater(
            forecast['forecast_monthly_conservative'],
            forecast['forecast_monthly'],
        )

        # Forecast should be reasonable (about 3000 with 5% growth)
        self.assertGreater(forecast['forecast_monthly'], 2500)
        self.assertLess(forecast['forecast_monthly'], 5000)

    def test_cost_optimization(self) -> None:
        """Test cost optimization."""
        metrics = {
            'service1': {'replicas': 5, 'utilization': 0.3},
            'service2': {'replicas': 5, 'utilization': 0.3},
            'service3': {'replicas': 5, 'utilization': 0.3},
        }

        target_cost = 10.0  # USD/hour

        optimized = self.engine.optimize_cost(metrics, target_cost)

        # Should optimize replicas
        self.assertIn('service1', optimized)
        self.assertIn('service2', optimized)
        self.assertIn('service3', optimized)

        # All services should have at least 1 replica
        self.assertTrue(all(r >= 1 for r in optimized.values()))


if __name__ == '__main__':
    unittest.main()
