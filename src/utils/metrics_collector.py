"""Prometheus metrics collection and Kubernetes topology extraction.

Provides interfaces to collect time-series metrics and extract service
dependency graphs from Kubernetes clusters.
"""

import requests
import json
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import numpy as np


class MetricsCollector:
    """Collector for Prometheus metrics and Kubernetes topology.

    Interfaces with Prometheus for historical metrics and Kubernetes API
    for service discovery and dependency extraction.
    """

    def __init__(
        self,
        prometheus_url: str = 'http://localhost:9090',
        kubernetes_url: str = 'http://localhost:8001',
    ) -> None:
        """Initialize metrics collector.

        Args:
            prometheus_url: Prometheus server URL.
            kubernetes_url: Kubernetes API server URL (kubectl proxy).
        """
        self.prometheus_url = prometheus_url
        self.kubernetes_url = kubernetes_url
        self.session = requests.Session()

    def get_service_metrics(
        self,
        service_name: str,
        duration: str = '5m',
        step: str = '15s',
    ) -> Dict[str, np.ndarray]:
        """Query Prometheus for service metrics.

        Args:
            service_name: Kubernetes service name.
            duration: Duration of data to retrieve (e.g., '5m', '1h').
            step: Step interval for data points (e.g., '15s', '1m').

        Returns:
            Dictionary with metric names as keys and numpy arrays as values.
        """
        metrics = {
            'rps': np.array([]),
            'cpu_util': np.array([]),
            'memory_util': np.array([]),
            'latency_p95': np.array([]),
        }

        try:
            # Calculate time range
            end_time = datetime.now()
            start_time = end_time - self._parse_duration(duration)

            # Query RPS (requests per second)
            rps_query = f'rate(http_requests_total{{service="{service_name}"}}[1m])'
            rps_result = self._query_prometheus(
                rps_query, start_time, end_time, step
            )
            if rps_result:
                metrics['rps'] = np.array(rps_result)

            # Query CPU utilization
            cpu_query = f'container_cpu_usage_seconds_total{{pod=~".*{service_name}.*"}}'
            cpu_result = self._query_prometheus(
                cpu_query, start_time, end_time, step
            )
            if cpu_result:
                metrics['cpu_util'] = np.array(cpu_result)

            # Query memory utilization
            mem_query = f'container_memory_usage_bytes{{pod=~".*{service_name}.*"}}'
            mem_result = self._query_prometheus(
                mem_query, start_time, end_time, step
            )
            if mem_result:
                metrics['memory_util'] = np.array(mem_result)

            # Query latency P95
            latency_query = f'histogram_quantile(0.95, http_request_duration_seconds_bucket{{service="{service_name}"}})'
            latency_result = self._query_prometheus(
                latency_query, start_time, end_time, step
            )
            if latency_result:
                metrics['latency_p95'] = np.array(latency_result)

        except Exception as e:
            print(f"Error collecting metrics for {service_name}: {e}")

        return metrics

    def get_topology_graph(
        self,
        namespace: str = 'default',
    ) -> Dict[str, List[str]]:
        """Extract service dependency graph from Kubernetes.

        Uses pod labels and network policies to infer dependencies.

        Args:
            namespace: Kubernetes namespace.

        Returns:
            Dictionary mapping service names to lists of dependent services.
        """
        topology = {}

        try:
            # Get all pods in namespace
            pods_url = f"{self.kubernetes_url}/api/v1/namespaces/{namespace}/pods"
            pods_response = self.session.get(pods_url)
            pods_data = pods_response.json()

            # Extract service-to-service dependencies from pod labels
            for pod in pods_data.get('items', []):
                labels = pod.get('metadata', {}).get('labels', {})
                service_name = labels.get('app', labels.get('app.kubernetes.io/name'))

                if service_name:
                    if service_name not in topology:
                        topology[service_name] = []

                    # Check environment variables for dependencies
                    containers = pod.get('spec', {}).get('containers', [])
                    for container in containers:
                        env_vars = container.get('env', [])
                        for env_var in env_vars:
                            if 'DEPENDS_ON' in env_var.get('name', ''):
                                dep_service = env_var.get('value', '')
                                if dep_service and dep_service not in topology[service_name]:
                                    topology[service_name].append(dep_service)

            # Also extract from network policies if available
            try:
                netpol_url = f"{self.kubernetes_url}/apis/networking.k8s.io/v1/namespaces/{namespace}/networkpolicies"
                netpol_response = self.session.get(netpol_url)
                netpol_data = netpol_response.json()

                for policy in netpol_data.get('items', []):
                    pod_selector = policy.get('spec', {}).get('podSelector', {}).get('matchLabels', {})
                    from_rules = policy.get('spec', {}).get('ingress', [])

                    for rule in from_rules:
                        for from_entry in rule.get('from', []):
                            from_labels = from_entry.get('podSelector', {}).get('matchLabels', {})
                            from_service = from_labels.get('app')

                            for pod_label_key, pod_label_val in pod_selector.items():
                                if pod_label_key == 'app' and from_service:
                                    if pod_label_val not in topology:
                                        topology[pod_label_val] = []
                                    if from_service not in topology[pod_label_val]:
                                        topology[pod_label_val].append(from_service)

            except Exception:
                pass  # Network policies may not be available

        except Exception as e:
            print(f"Error extracting topology from Kubernetes: {e}")

        return topology

    def _query_prometheus(
        self,
        query: str,
        start_time: datetime,
        end_time: datetime,
        step: str,
    ) -> List[float]:
        """Query Prometheus for time-series data.

        Args:
            query: PromQL query string.
            start_time: Start timestamp.
            end_time: End timestamp.
            step: Step interval.

        Returns:
            List of metric values.
        """
        try:
            url = f"{self.prometheus_url}/api/v1/query_range"
            params = {
                'query': query,
                'start': int(start_time.timestamp()),
                'end': int(end_time.timestamp()),
                'step': step,
            }

            response = self.session.get(url, params=params, timeout=10)
            data = response.json()

            if data.get('status') == 'success':
                results = data.get('data', {}).get('result', [])
                if results:
                    # Extract values from first result
                    values = results[0].get('values', [])
                    return [float(val[1]) for val in values]

        except Exception as e:
            print(f"Error querying Prometheus: {e}")

        return []

    def _parse_duration(self, duration_str: str) -> timedelta:
        """Parse duration string to timedelta.

        Args:
            duration_str: Duration string (e.g., '5m', '1h', '2d').

        Returns:
            Parsed timedelta.
        """
        import re

        match = re.match(r'(\d+)([smhd])', duration_str)
        if not match:
            return timedelta(minutes=5)

        value, unit = int(match.group(1)), match.group(2)

        if unit == 's':
            return timedelta(seconds=value)
        elif unit == 'm':
            return timedelta(minutes=value)
        elif unit == 'h':
            return timedelta(hours=value)
        elif unit == 'd':
            return timedelta(days=value)

        return timedelta(minutes=5)
