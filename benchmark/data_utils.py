"""
Data loading utilities for TU Dortmund graph datasets.
"""

import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import gudhi


def load_tu_dataset(name: str, data_dir: str = "./data") -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Load a TU Dortmund graph dataset.
    
    Parameters
    ----------
    name : str
        Dataset name (e.g., 'PROTEINS')
    data_dir : str
        Directory containing datasets
    
    Returns
    -------
    graphs : list of ndarray
        List of adjacency matrices
    labels : ndarray
        Graph labels (0-indexed)
    """
    path = Path(data_dir) / name
    
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset {name} not found in {data_dir}. "
            f"Run: python download_datasets.py --datasets {name}"
        )
    
    # Read graph indicator
    graph_indicator = np.loadtxt(path / f"{name}_graph_indicator.txt", dtype=int)
    
    # Read edges
    edges_file = path / f"{name}_A.txt"
    edges = np.loadtxt(edges_file, delimiter=",", dtype=int)
    
    # Read labels
    labels = np.loadtxt(path / f"{name}_graph_labels.txt", dtype=int)
    
    # Build adjacency matrices
    n_graphs = labels.shape[0]
    graphs = []
    
    for g_id in range(1, n_graphs + 1):
        node_mask = graph_indicator == g_id
        node_indices = np.where(node_mask)[0]
        n_nodes = len(node_indices)
        
        if n_nodes == 0:
            graphs.append(np.zeros((0, 0)))
            continue
        
        # Create global to local index mapping
        global_to_local = {
            global_idx + 1: local_idx 
            for local_idx, global_idx in enumerate(node_indices)
        }
        
        # Build adjacency matrix
        adj = np.zeros((n_nodes, n_nodes))
        for src, dst in edges:
            if src in global_to_local and dst in global_to_local:
                i, j = global_to_local[src], global_to_local[dst]
                adj[i, j] = adj[j, i] = 1
        
        graphs.append(adj)
    
    # Convert labels to 0-indexed
    labels = labels - labels.min()
    
    return graphs, labels


def compute_graph_persistence(
    adj: np.ndarray,
    filtration: str = "degree",
    max_dim: int = 1
) -> dict:
    """
    Compute persistence diagram from graph adjacency matrix.
    
    Parameters
    ----------
    adj : ndarray
        Adjacency matrix
    filtration : {'degree', 'betweenness', 'random'}
        Vertex filtration type
    max_dim : int
        Maximum homology dimension
    
    Returns
    -------
    diagram : dict
        {dim: ndarray of shape (n, 2)} with birth/death pairs
    """
    n = adj.shape[0]
    
    if n == 0:
        return {d: np.array([]).reshape(0, 2) for d in range(max_dim + 1)}
    
    # Compute filtration values
    if filtration == "degree":
        degrees = adj.sum(axis=1)
        max_val = max(degrees.max(), 1)
        vertex_values = degrees / max_val
    elif filtration == "betweenness":
        # Simple approximation using degree
        degrees = adj.sum(axis=1)
        max_val = max(degrees.max(), 1)
        vertex_values = degrees / max_val
    elif filtration == "random":
        vertex_values = np.random.rand(n)
    else:
        raise ValueError(f"Unknown filtration: {filtration}")
    
    # Build filtered simplicial complex
    st = gudhi.SimplexTree()
    
    # Add vertices
    for i in range(n):
        st.insert([i], filtration=float(vertex_values[i]))
    
    # Add edges
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j] > 0:
                edge_filt = max(vertex_values[i], vertex_values[j])
                st.insert([i, j], filtration=float(edge_filt))
    
    # Expand to include triangles (and higher if needed)
    st.expansion(max_dim + 1)
    
    # Compute persistence
    st.compute_persistence()
    
    # Convert to dict format
    diagrams = {d: [] for d in range(max_dim + 1)}
    for dim, (birth, death) in st.persistence():
        if dim <= max_dim:
            diagrams[dim].append([birth, death])
    
    return {
        d: np.array(pts) if pts else np.array([]).reshape(0, 2)
        for d, pts in diagrams.items()
    }

def graphs_to_diagrams(
    graphs: List[np.ndarray],
    filtration: str = "degree",
    max_dim: int = 1,
    n_jobs: int = 1,
    verbose: bool = True
) -> List[dict]:
    """
    Convert list of graphs to persistence diagrams.
    
    Parameters
    ----------
    graphs : list of ndarray
        Adjacency matrices
    filtration : str
        Filtration type
    max_dim : int
        Maximum homology dimension
    n_jobs : int
        Number of parallel jobs (1 = sequential)
    verbose : bool
        Print progress
    
    Returns
    -------
    diagrams : list of dict
    """
    if n_jobs == 1:
        diagrams = []
        for i, adj in enumerate(graphs):
            if verbose and i % 100 == 0:
                print(f"  Processing graph {i+1}/{len(graphs)}")
            diagrams.append(compute_graph_persistence(adj, filtration, max_dim))
        return diagrams
    else:
        from joblib import Parallel, delayed
        return Parallel(n_jobs=n_jobs, verbose=10 if verbose else 0)(
            delayed(compute_graph_persistence)(adj, filtration, max_dim)
            for adj in graphs
        )


def get_dataset_info(name: str, data_dir: str = "./data") -> dict:
    """Get dataset statistics."""
    graphs, labels = load_tu_dataset(name, data_dir)
    
    n_nodes = [g.shape[0] for g in graphs]
    n_edges = [int(g.sum() / 2) for g in graphs]
    
    return {
        "name": name,
        "n_graphs": len(graphs),
        "n_classes": len(np.unique(labels)),
        "class_distribution": dict(zip(*np.unique(labels, return_counts=True))),
        "avg_nodes": np.mean(n_nodes),
        "std_nodes": np.std(n_nodes),
        "avg_edges": np.mean(n_edges),
        "std_edges": np.std(n_edges),
    }
