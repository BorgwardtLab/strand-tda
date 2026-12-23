"""Pytest fixtures for STRAND tests."""

import pytest
import numpy as np


@pytest.fixture
def sample_gudhi_diagram():
    """Sample persistence diagram in GUDHI format."""
    return [
        (0, (0.0, 0.5)),
        (0, (0.0, 0.8)),
        (0, (0.0, np.inf)),
        (1, (0.3, 0.6)),
        (1, (0.4, 0.9)),
        (1, (0.5, 1.2)),
    ]


@pytest.fixture
def sample_ripser_diagram():
    """Sample persistence diagram in Ripser format."""
    return {
        0: np.array([[0.0, 0.5], [0.0, 0.8], [0.0, np.inf]]),
        1: np.array([[0.3, 0.6], [0.4, 0.9], [0.5, 1.2]]),
    }


@pytest.fixture
def sample_giotto_diagram():
    """Sample persistence diagram in giotto-tda format."""
    return np.array([
        [0.0, 0.5, 0],
        [0.0, 0.8, 0],
        [0.0, np.inf, 0],
        [0.3, 0.6, 1],
        [0.4, 0.9, 1],
        [0.5, 1.2, 1],
    ])


@pytest.fixture
def synthetic_diagrams_two_classes():
    """
    Generate synthetic persistence diagrams for two classes.
    
    Class 0: Shorter persistence (exponential with mean 0.3)
    Class 1: Longer persistence (exponential with mean 0.6)
    
    Returns
    -------
    diagrams_class0 : list
        30 diagrams from class 0
    diagrams_class1 : list
        30 diagrams from class 1
    """
    np.random.seed(42)
    n_diagrams = 30
    n_points = 20
    
    diagrams_class0 = []
    diagrams_class1 = []
    
    for _ in range(n_diagrams):
        # Class 0: shorter persistence
        births0 = np.random.uniform(0, 0.5, n_points)
        deaths0 = births0 + np.random.exponential(0.3, n_points)
        diag0 = {
            0: np.column_stack([np.zeros(5), np.random.exponential(0.3, 5)]),
            1: np.column_stack([births0, deaths0]),
        }
        diagrams_class0.append(diag0)
        
        # Class 1: longer persistence
        births1 = np.random.uniform(0, 0.5, n_points)
        deaths1 = births1 + np.random.exponential(0.6, n_points)
        diag1 = {
            0: np.column_stack([np.zeros(5), np.random.exponential(0.6, 5)]),
            1: np.column_stack([births1, deaths1]),
        }
        diagrams_class1.append(diag1)
    
    return diagrams_class0, diagrams_class1


@pytest.fixture
def synthetic_diagrams_giotto():
    """Generate synthetic diagrams in giotto-tda format for benchmarking."""
    np.random.seed(42)
    n_samples = 60
    n_points = 25
    
    diagrams = []
    labels = []
    
    for i in range(n_samples):
        # Class 0: shorter persistence
        if i < n_samples // 2:
            births = np.random.uniform(0, 0.5, n_points)
            persistence = np.random.exponential(0.3, n_points)
            labels.append(0)
        # Class 1: longer persistence
        else:
            births = np.random.uniform(0, 0.5, n_points)
            persistence = np.random.exponential(0.6, n_points)
            labels.append(1)
        
        deaths = births + persistence
        dims = np.ones(n_points)  # H1 features
        
        # Add some H0 features
        h0_deaths = np.random.exponential(0.4, 5)
        h0_births = np.zeros(5)
        h0_dims = np.zeros(5)
        
        all_births = np.concatenate([h0_births, births])
        all_deaths = np.concatenate([h0_deaths, deaths])
        all_dims = np.concatenate([h0_dims, dims])
        
        diagram = np.column_stack([all_births, all_deaths, all_dims])
        diagrams.append(diagram)
    
    return diagrams, np.array(labels)
