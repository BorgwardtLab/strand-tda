"""Input format parsers for persistence diagrams."""

import numpy as np
from typing import Any, Dict

# Type alias for any supported diagram format
DiagramLike = Any


def parse_diagram(diagram: DiagramLike, format: str = "auto") -> Dict[int, np.ndarray]:
    """
    Convert persistence diagram from various formats to standard dict.
    
    Parameters
    ----------
    diagram : persistence diagram
        Input in any supported format.
    format : {'auto', 'gudhi', 'ripser', 'giotto', 'dict'}
        Input format. If 'auto', attempts detection.
    
    Returns
    -------
    parsed : dict
        {dim: ndarray of shape (n_points, 2)} with [birth, death] columns.
    
    Examples
    --------
    >>> # GUDHI format
    >>> gudhi_diag = [(0, (0.0, 0.5)), (0, (0.0, np.inf)), (1, (0.3, 0.8))]
    >>> parsed = parse_diagram(gudhi_diag, format='gudhi')
    >>> parsed[0].shape
    (2, 2)
    
    >>> # Ripser format
    >>> ripser_diag = {0: np.array([[0, 0.5], [0, np.inf]]), 1: np.array([[0.3, 0.8]])}
    >>> parsed = parse_diagram(ripser_diag, format='ripser')
    
    >>> # giotto-tda format
    >>> giotto_diag = np.array([[0, 0.5, 0], [0, np.inf, 0], [0.3, 0.8, 1]])
    >>> parsed = parse_diagram(giotto_diag, format='giotto')
    """
    if format == "auto":
        format = _detect_format(diagram)
    
    parsers = {
        "gudhi": _parse_gudhi,
        "ripser": _parse_ripser,
        "giotto": _parse_giotto,
        "dict": _parse_dict,
    }
    
    if format not in parsers:
        raise ValueError(f"Unknown format: {format}. Supported: {list(parsers.keys())}")
    
    return parsers[format](diagram)


def _detect_format(diagram: DiagramLike) -> str:
    """Auto-detect diagram format."""
    # GUDHI: list of (dim, (birth, death))
    if isinstance(diagram, list) and len(diagram) > 0:
        first = diagram[0]
        if isinstance(first, tuple) and len(first) == 2:
            if isinstance(first[0], (int, np.integer)) and isinstance(first[1], tuple):
                return "gudhi"
    
    # Ripser/scikit-tda: dict of arrays
    if isinstance(diagram, dict):
        return "ripser"
    
    # giotto-tda: array with 3 columns (birth, death, dim)
    if isinstance(diagram, np.ndarray):
        if diagram.ndim == 2 and diagram.shape[1] == 3:
            return "giotto"
        elif diagram.ndim == 2 and diagram.shape[1] == 2:
            return "dict"
    
    raise ValueError(
        f"Could not detect format for {type(diagram)}. "
        "Please specify format explicitly."
    )


def _parse_gudhi(diagram: list) -> Dict[int, np.ndarray]:
    """
    Parse GUDHI format: [(dim, (birth, death)), ...]
    
    GUDHI's simplex_tree.persistence() returns this format.
    """
    result: Dict[int, list] = {}
    
    for item in diagram:
        dim, (birth, death) = item
        dim = int(dim)
        if dim not in result:
            result[dim] = []
        result[dim].append([birth, death])
    
    return {d: np.array(pts) for d, pts in result.items()}


def _parse_ripser(diagram: dict) -> Dict[int, np.ndarray]:
    """
    Parse Ripser format: {dim: array of shape (n, 2)}
    
    Ripser and scikit-tda use this format.
    """
    return {int(d): np.atleast_2d(np.array(arr)) for d, arr in diagram.items()}


def _parse_giotto(diagram: np.ndarray) -> Dict[int, np.ndarray]:
    """
    Parse giotto-tda format: array of shape (n, 3) with (birth, death, dim).
    
    giotto-tda's VietorisRipsPersistence returns (n_samples, n_points, 3).
    This parses a single diagram of shape (n_points, 3).
    """
    result: Dict[int, list] = {}
    
    for row in diagram:
        birth, death, dim = row[0], row[1], int(row[2])
        if dim not in result:
            result[dim] = []
        result[dim].append([birth, death])
    
    return {d: np.array(pts) for d, pts in result.items()}


def _parse_dict(diagram: DiagramLike) -> Dict[int, np.ndarray]:
    """
    Parse simple dict or array format.
    
    If array of shape (n, 2), assumes H0.
    """
    if isinstance(diagram, np.ndarray):
        return {0: np.atleast_2d(diagram)}
    return {int(k): np.atleast_2d(np.array(v)) for k, v in diagram.items()}
