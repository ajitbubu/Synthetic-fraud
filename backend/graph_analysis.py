"""
Graph analysis module for fraud detection.
Implements network graph features and relationship analysis.
"""
from typing import Dict, List, Tuple, Set, Optional, Any
import networkx as nx
import numpy as np
from collections import defaultdict, Counter
import community as community_louvain
from node2vec import Node2Vec
from karateclub import Graph2Vec

class FraudGraphAnalyzer:
    """Analyzes transaction and relationship graphs for fraud detection."""
    
    def __init__(self, directed: bool = True, weighted: bool = True):
        """Initialize the graph analyzer.
        
        Args:
            directed: Whether the graph is directed
            weighted: Whether to use edge weights
        """
        self.directed = directed
        self.weighted = weighted
        self.graph = nx.DiGraph() if directed else nx.Graph()
        self.node_features = {}
        self.edge_features = {}
        self.communities = None
        self.node2vec_model = None
        self.graph2vec_model = None
    
    def add_transaction(self, from_node: Any, to_node: Any, 
                       transaction_data: Dict[str, Any] = None) -> None:
        """Add a transaction to the graph.
        
        Args:
            from_node: Source node ID
            to_node: Target node ID
            transaction_data: Dictionary of transaction attributes
        """
        weight = 1.0
        if transaction_data and 'amount' in transaction_data:
            weight = float(transaction_data['amount'])
        
        if self.graph.has_edge(from_node, to_node) and self.weighted:
            self.graph[from_node][to_node]['weight'] += weight
            if 'transactions' in self.graph[from_node][to_node]:
                self.graph[from_node][to_node]['transactions'].append(transaction_data)
        else:
            edge_attrs = {'weight': weight}
            if transaction_data:
                edge_attrs['transactions'] = [transaction_data]
            self.graph.add_edge(from_node, to_node, **edge_attrs)
        
        # Update node features
        self._update_node_features(from_node, to_node, transaction_data)
    
    def _update_node_features(self, from_node: Any, to_node: Any, 
                            transaction_data: Dict[str, Any] = None) -> None:
        """Update node features based on transactions."""
        for node in [from_node, to_node]:
            if node not in self.node_features:
                self.node_features[node] = {
                    'degree': 0,
                    'in_degree': 0,
                    'out_degree': 0,
                    'total_amount': 0,
                    'transaction_count': 0,
                    'first_seen': None,
                    'last_seen': None,
                    'connected_components': set(),
                    'neighbors': set(),
                    'transaction_times': []
                }
            
            # Update timestamps
            if transaction_data and 'timestamp' in transaction_data:
                ts = transaction_data['timestamp']
                if not self.node_features[node]['first_seen'] or ts < self.node_features[node]['first_seen']:
                    self.node_features[node]['first_seen'] = ts
                if not self.node_features[node]['last_seen'] or ts > self.node_features[node]['last_seen']:
                    self.node_features[node]['last_seen'] = ts
                self.node_features[node]['transaction_times'].append(ts)
            
            # Update amounts and counts
            if transaction_data and 'amount' in transaction_data:
                self.node_features[node]['total_amount'] += float(transaction_data['amount'])
            self.node_features[node]['transaction_count'] += 1
    
    def calculate_graph_metrics(self) -> Dict[str, Any]:
        """Calculate various graph metrics."""
        if not self.graph.nodes():
            return {}
        
        metrics = {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'is_directed': self.directed,
            'is_weighted': self.weighted,
            'is_connected': nx.is_weakly_connected(self.graph) if self.directed else nx.is_connected(self.graph),
            'components': nx.number_weakly_connected_components(self.graph) if self.directed 
                         else nx.number_connected_components(self.graph),
            'average_clustering': nx.average_clustering(self.graph),
            'transitivity': nx.transitivity(self.graph),
        }
        
        # Degree distribution
        degrees = [d for n, d in self.graph.degree()]
        if degrees:
            metrics.update({
                'avg_degree': np.mean(degrees),
                'max_degree': max(degrees),
                'min_degree': min(degrees),
                'degree_std': np.std(degrees)
            })
        
        # Centrality measures (sample a subset of nodes for large graphs)
        nodes = list(self.graph.nodes())
        sample_size = min(100, len(nodes))
        sample_nodes = np.random.choice(nodes, size=sample_size, replace=False)
        
        try:
            betweenness = nx.betweenness_centrality_subset(
                self.graph, sample_nodes, sample_nodes, normalized=True, weight='weight'
            )
            metrics['avg_betweenness'] = np.mean(list(betweenness.values()))
        except:
            pass
            
        try:
            closeness = nx.closeness_centrality_subset(
                self.graph, sample_nodes, sample_nodes, distance='weight'
            )
            metrics['avg_closeness'] = np.mean(list(closeness.values()))
        except:
            pass
        
        return metrics
    
    def detect_communities(self, resolution: float = 1.0) -> Dict[Any, int]:
        """Detect communities using the Louvain method."""
        if not self.graph.edges():
            return {}
            
        if self.directed:
            # Convert to undirected for community detection
            undirected_graph = self.graph.to_undirected()
            partition = community_louvain.best_partition(undirected_graph, resolution=resolution)
        else:
            partition = community_louvain.best_partition(self.graph, resolution=resolution)
        
        self.communities = partition
        
        # Update node features with community info
        for node, community_id in partition.items():
            if node in self.node_features:
                self.node_features[node]['community'] = community_id
        
        return partition
    
    def calculate_node_embeddings(self, dimensions: int = 64, walk_length: int = 30, 
                                num_walks: int = 200, workers: int = 4, 
                                window: int = 10, min_count: int = 1) -> Dict[Any, List[float]]:
        """Calculate node embeddings using Node2Vec."""
        if not self.graph.edges():
            return {}
        
        # Precompute probabilities and generate walks
        node2vec = Node2Vec(
            self.graph,
            dimensions=dimensions,
            walk_length=walk_length,
            num_walks=num_walks,
            workers=workers,
            weight_key='weight' if self.weighted else None
        )
        
        # Train Node2Vec model
        model = node2vec.fit(
            window=window, 
            min_count=min_count, 
            batch_words=4,
            workers=workers
        )
        
        self.node2vec_model = model
        
        # Get embeddings for all nodes
        embeddings = {}
        for node in self.graph.nodes():
            if str(node) in model.wv:
                embeddings[node] = model.wv[str(node)]
                
                # Store in node features
                if node in self.node_features:
                    self.node_features[node]['embedding'] = embeddings[node]
        
        return embeddings
    
    def calculate_graph_embeddings(self, dimensions: int = 64) -> Dict[Any, List[float]]:
        """Calculate graph-level embeddings using Graph2Vec."""
        if not self.graph.edges():
            return {}
        
        # Convert to undirected graph for Graph2Vec
        undirected_graph = self.graph.to_undirected()
        
        # Initialize Graph2Vec model
        model = Graph2Vec(dimensions=dimensions)
        
        # Fit on the graph
        model.fit([undirected_graph])
        self.graph2vec_model = model
        
        # Get graph embedding
        graph_embedding = model.get_embedding()
        
        return {'graph_embedding': graph_embedding[0].tolist()}
    
    def detect_anomalies(self, method: str = 'lof', **kwargs) -> Dict[Any, float]:
        """Detect anomalous nodes in the graph.
        
        Args:
            method: Anomaly detection method ('lof', 'iforest', 'gaussian')
            **kwargs: Additional arguments for the anomaly detection method
            
        Returns:
            Dictionary mapping node IDs to anomaly scores
        """
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
        from sklearn.covariance import EllipticEnvelope
        from sklearn.preprocessing import StandardScaler
        
        if not self.node_features:
            return {}
        
        # Prepare features for anomaly detection
        features = []
        node_ids = []
        
        for node_id, features_dict in self.node_features.items():
            # Create a feature vector for each node
            feature_vec = [
                features_dict.get('degree', 0),
                features_dict.get('in_degree', 0),
                features_dict.get('out_degree', 0),
                features_dict.get('total_amount', 0),
                features_dict.get('transaction_count', 0),
                len(features_dict.get('neighbors', set())),
                features_dict.get('pagerank', 0),
                features_dict.get('betweenness', 0),
                features_dict.get('closeness', 0),
                features_dict.get('eigenvector', 0)
            ]
            
            # Add community if available
            if 'community' in features_dict:
                feature_vec.append(features_dict['community'])
            
            features.append(feature_vec)
            node_ids.append(node_id)
        
        if not features:
            return {}
        
        # Scale features
        scaler = StandardScaler()
        X = scaler.fit_transform(features)
        
        # Fit anomaly detection model
        if method == 'lof':
            model = LocalOutlierFactor(
                n_neighbors=kwargs.get('n_neighbors', 20),
                contamination=kwargs.get('contamination', 0.1),
                novelty=False
            )
            scores = -model.fit_predict(X)  # Negative scores (higher is more anomalous)
        
        elif method == 'iforest':
            model = IsolationForest(
                n_estimators=kwargs.get('n_estimators', 100),
                contamination=kwargs.get('contamination', 0.1),
                random_state=42
            )
            scores = -model.fit_predict(X)  # Negative scores (higher is more anomalous)
        
        elif method == 'gaussian':
            model = EllipticEnvelope(
                contamination=kwargs.get('contamination', 0.1),
                random_state=42
            )
            scores = -model.fit_predict(X)  # Negative scores (higher is more anomalous)
        
        else:
            raise ValueError(f"Unknown anomaly detection method: {method}")
        
        # Map scores back to node IDs
        anomaly_scores = {node_id: float(score) for node_id, score in zip(node_ids, scores)}
        
        # Update node features with anomaly scores
        for node_id, score in anomaly_scores.items():
            if node_id in self.node_features:
                self.node_features[node_id]['anomaly_score'] = score
        
        return anomaly_scores
    
    def find_fraud_rings(self, min_ring_size: int = 3, max_ring_size: int = 10) -> List[Set[Any]]:
        """Detect potential fraud rings in the graph."""
        if not self.graph.edges():
            return []
        
        # Convert to undirected graph for cycle detection
        undirected_graph = self.graph.to_undirected()
        
        # Find all cycles of specified lengths
        cycles = []
        for cycle in nx.simple_cycles(self.graph):
            if min_ring_size <= len(cycle) <= max_ring_size:
                cycles.append(set(cycle))
        
        # Filter for suspicious patterns
        suspicious_rings = []
        for cycle in cycles:
            # Additional criteria for fraud rings
            if self._is_suspicious_ring(cycle):
                suspicious_rings.append(cycle)
        
        return suspicious_rings
    
    def _is_suspicious_ring(self, nodes: Set[Any]) -> bool:
        """Determine if a set of nodes forms a suspicious ring."""
        if len(nodes) < 3:
            return False
        
        # Check for shared attributes (e.g., same IP, device, etc.)
        shared_attributes = self._get_shared_attributes(nodes)
        
        # Check for unusual transaction patterns
        unusual_patterns = self._check_unusual_patterns(nodes)
        
        # Consider it suspicious if there are shared attributes or unusual patterns
        return len(shared_attributes) > 1 or unusual_patterns
    
    def _get_shared_attributes(self, nodes: Set[Any]) -> Dict[str, Set[Any]]:
        """Find attributes shared among a set of nodes."""
        if not nodes:
            return {}
        
        # Get all attributes for the nodes
        all_attributes = {}
        for node in nodes:
            if node in self.node_features:
                for attr, value in self.node_features[node].items():
                    if attr not in all_attributes:
                        all_attributes[attr] = set()
                    all_attributes[attr].add(value)
        
        # Find attributes shared by multiple nodes
        shared = {}
        for attr, values in all_attributes.items():
            if len(values) < len(nodes):  # Not all values are unique
                shared[attr] = values
        
        return shared
    
    def _check_unusual_patterns(self, nodes: Set[Any]) -> bool:
        """Check for unusual transaction patterns among nodes."""
        if len(nodes) < 2:
            return False
        
        # Check for circular transactions
        node_list = list(nodes)
        circular = all(
            self.graph.has_edge(node_list[i], node_list[(i+1) % len(node_list)])
            for i in range(len(node_list))
        )
        
        # Check for rapid transactions between nodes
        rapid_transactions = False
        if len(node_list) >= 2:
            for i in range(len(node_list)):
                for j in range(i+1, len(node_list)):
                    a, b = node_list[i], node_list[j]
                    if self.graph.has_edge(a, b) and self.graph.has_edge(b, a):
                        edge_ab = self.graph[a][b]
                        edge_ba = self.graph[b][a]
                        
                        # Check for rapid back-and-forth transactions
                        if 'transactions' in edge_ab and 'transactions' in edge_ba:
                            times_ab = sorted([t.get('timestamp', 0) for t in edge_ab['transactions']])
                            times_ba = sorted([t.get('timestamp', 0) for t in edge_ba['transactions']])
                            
                            if times_ab and times_ba:
                                time_diff = abs(times_ab[0] - times_ba[-1])
                                if time_diff < 3600:  # Transactions within 1 hour
                                    rapid_transactions = True
                                    break
        
        return circular or rapid_transactions
    
    def get_node_features(self, node_id: Any) -> Dict[str, Any]:
        """Get all features for a specific node."""
        return self.node_features.get(node_id, {})
    
    def get_graph_summary(self) -> Dict[str, Any]:
        """Get a summary of the graph structure and metrics."""
        metrics = self.calculate_graph_metrics()
        
        summary = {
            'nodes': self.graph.number_of_nodes(),
            'edges': self.graph.number_of_edges(),
            'density': metrics.get('density', 0),
            'is_connected': metrics.get('is_connected', False),
            'components': metrics.get('components', 0),
            'average_degree': metrics.get('avg_degree', 0),
            'clustering': metrics.get('average_clustering', 0),
            'transitivity': metrics.get('transitivity', 0)
        }
        
        # Add community info if available
        if self.communities:
            community_sizes = Counter(self.communities.values())
            summary.update({
                'communities': len(community_sizes),
                'largest_community': max(community_sizes.values(), default=0),
                'avg_community_size': sum(community_sizes.values()) / len(community_sizes) if community_sizes else 0
            })
        
        return summary
