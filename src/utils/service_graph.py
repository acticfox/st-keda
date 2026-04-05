"""Service dependency graph management.

Provides data structure for representing and analyzing service topologies
in microservice architectures.
"""

import numpy as np
import yaml
from typing import Dict, List, Set, Optional, Tuple, Type
import json


class ServiceGraph:
    """Service dependency graph for topology-aware processing.

    Represents microservice dependencies and enables topology-based
    operations like neighbor aggregation and weight sharing.
    """

    def __init__(self) -> None:
        """Initialize empty service graph."""
        self.services: Dict[str, int] = {}  # service_name -> index
        self.edges: List[Tuple[int, int, float]] = []  # (source, target, weight)
        self.adjacency_matrix: Optional[np.ndarray] = None

    def add_service(self, name: str) -> int:
        """Add a service to the graph.

        Args:
            name: Service name.

        Returns:
            Service index.
        """
        if name not in self.services:
            self.services[name] = len(self.services)
            self.adjacency_matrix = None  # Reset cache

        return self.services[name]

    def add_dependency(
        self,
        source: str,
        target: str,
        weight: float = 1.0,
    ) -> None:
        """Add a dependency edge between two services.

        Args:
            source: Source service name.
            target: Target service name (depends on source).
            weight: Edge weight (default 1.0).
        """
        source_idx = self.add_service(source)
        target_idx = self.add_service(target)

        # Check if edge already exists
        for i, (s, t, _) in enumerate(self.edges):
            if s == source_idx and t == target_idx:
                self.edges[i] = (source_idx, target_idx, weight)
                self.adjacency_matrix = None
                return

        self.edges.append((source_idx, target_idx, weight))
        self.adjacency_matrix = None

    def get_adjacency_matrix(self) -> np.ndarray:
        """Get adjacency matrix representation.

        Returns:
            Numpy array of shape (num_services, num_services).
        """
        if self.adjacency_matrix is not None:
            return self.adjacency_matrix

        num_services = len(self.services)
        matrix = np.zeros((num_services, num_services), dtype=np.float32)

        for source, target, weight in self.edges:
            matrix[source, target] = weight

        self.adjacency_matrix = matrix
        return matrix

    def get_neighbors(self, service_name: str) -> Dict[str, float]:
        """Get dependent services (neighbors) of a service.

        Args:
            service_name: Service name.

        Returns:
            Dictionary mapping neighbor names to edge weights.
        """
        if service_name not in self.services:
            return {}

        service_idx = self.services[service_name]
        neighbors = {}

        for source, target, weight in self.edges:
            if source == service_idx:
                # Find target service name
                target_name = next(
                    (name for name, idx in self.services.items() if idx == target),
                    None
                )
                if target_name:
                    neighbors[target_name] = weight

        return neighbors

    def get_reverse_neighbors(self, service_name: str) -> Dict[str, float]:
        """Get services that depend on this service.

        Args:
            service_name: Service name.

        Returns:
            Dictionary mapping dependent service names to edge weights.
        """
        if service_name not in self.services:
            return {}

        service_idx = self.services[service_name]
        dependents = {}

        for source, target, weight in self.edges:
            if target == service_idx:
                source_name = next(
                    (name for name, idx in self.services.items() if idx == source),
                    None
                )
                if source_name:
                    dependents[source_name] = weight

        return dependents

    @classmethod
    def from_kubernetes(
        cls,
        namespace: str = 'default',
    ) -> 'ServiceGraph':
        """Load service graph from Kubernetes cluster.

        Args:
            namespace: Kubernetes namespace.

        Returns:
            ServiceGraph instance.
        """
        from .metrics_collector import MetricsCollector

        collector = MetricsCollector()
        topology = collector.get_topology_graph(namespace)

        graph = cls()
        for service_name, dependencies in topology.items():
            graph.add_service(service_name)
            for dep in dependencies:
                graph.add_dependency(service_name, dep)

        return graph

    @classmethod
    def from_yaml(cls, filepath: str) -> 'ServiceGraph':
        """Load service graph from YAML file.

        Expected YAML format:
        services:
          - name: frontend
          - name: backend
        dependencies:
          - source: frontend
            target: backend
            weight: 1.0

        Args:
            filepath: Path to YAML file.

        Returns:
            ServiceGraph instance.
        """
        with open(filepath, 'r') as f:
            config = yaml.safe_load(f)

        graph = cls()

        # Add services
        for service in config.get('services', []):
            graph.add_service(service['name'])

        # Add dependencies
        for dep in config.get('dependencies', []):
            graph.add_dependency(
                dep['source'],
                dep['target'],
                dep.get('weight', 1.0),
            )

        return graph

    def to_dict(self) -> Dict:
        """Convert to dictionary representation.

        Returns:
            Dictionary with 'services' and 'dependencies' keys.
        """
        return {
            'services': [
                {'name': name, 'index': idx}
                for name, idx in sorted(self.services.items(), key=lambda x: x[1])
            ],
            'dependencies': [
                {
                    'source': next(
                        name for name, idx in self.services.items() if idx == s
                    ),
                    'target': next(
                        name for name, idx in self.services.items() if idx == t
                    ),
                    'weight': float(w),
                }
                for s, t, w in self.edges
            ],
        }

    def to_yaml(self, filepath: str) -> None:
        """Save service graph to YAML file.

        Args:
            filepath: Output file path.
        """
        with open(filepath, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"ServiceGraph(num_services={len(self.services)}, "
            f"num_dependencies={len(self.edges)})"
        )
