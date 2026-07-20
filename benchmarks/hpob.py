"""
HPO-B benchmark implementation.

HPO-B provides tabular data from real hyperparameter optimization tasks,
enabling fast evaluation of BO methods on diverse search spaces.
"""

import os
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from .base import BaseBenchmark

try:
    from .hpob_handler_lib import HPOBHandler
    HPOB_AVAILABLE = True
except ImportError:
    HPOB_AVAILABLE = False


class HPOBBenchmark(BaseBenchmark):
    """
    HPO-B benchmark from pre-computed hyperparameter optimization data.
    
    HPO-B provides tabular benchmark data from real ML tasks. We adapt it
    to work as a traditional benchmark by looking up nearest neighbors
    in the tabular data.
    
    Features:
    - Multiple search spaces from real HPO tasks
    - Fast queries (tabular data via nearest neighbor lookup)
    - Various ML algorithms and datasets
    """
    
    def __init__(self,
                 search_space_id: str = '5527',
                 dataset_id: Optional[str] = None,
                 budget: int = 50,
                 **kwargs):
        """
        Initialize HPO-B benchmark.
        
        Args:
            search_space_id: HPO-B search space identifier (e.g., '4796', '5527', '5636')
            dataset_id: Specific dataset (None = first available)
            budget: Number of configurations to evaluate
            **kwargs: Additional arguments for BaseBenchmark
        """
        if not HPOB_AVAILABLE:
            raise ImportError("HPO-B handler not available. Download from GitHub")
        
        self.search_space_id = search_space_id
        
        # Load HPO-B handler
        try:
            hpob_data_dir = os.path.join(os.path.dirname(__file__), '../hpob-data')
            if not os.path.exists(hpob_data_dir):
                hpob_data_dir = './hpob-data'
            
            self.handler = HPOBHandler(root_dir=hpob_data_dir, mode='v3-test')
            
            # Get dimension from handler
            dimension = self.handler.get_search_space_dim(search_space_id)
            
            # Get available datasets for this search space
            datasets = self.handler.get_datasets(search_space_id)
            if dataset_id is None and len(datasets) > 0:
                dataset_id = datasets[0]
            self.dataset_id = dataset_id
            
            # Load the tabular data for direct lookup
            self.X_data = np.array(self.handler.meta_test_data[search_space_id][dataset_id]["X"])
            self.y_data = np.array(self.handler.meta_test_data[search_space_id][dataset_id]["y"])
            
            # Normalize y to [0, 1] where 0 is best (we minimize)
            y_min, y_max = np.min(self.y_data), np.max(self.y_data)
            self.y_data = (self.y_data - y_min) / (y_max - y_min + 1e-10)
            
        except Exception as e:
            raise RuntimeError(f"Could not load HPO-B data: {e}. Download from GitHub.")
        
        name = f"hpob_{search_space_id}"
        if dataset_id:
            name += f"_{dataset_id}"
        
        super().__init__(name=name, dimension=dimension, budget=budget, **kwargs)
    
    def evaluate(self, x: List[float]) -> float:
        """
        Evaluate configuration by finding nearest neighbor in tabular data.
        
        Args:
            x: Configuration vector (normalized [0,1])
            
        Returns:
            Objective value (validation error, minimization)
        """
        # Find nearest neighbor in X_data
        x = np.array(x)
        distances = np.linalg.norm(self.X_data - x, axis=1)
        nearest_idx = np.argmin(distances)
        
        return float(self.y_data[nearest_idx])
    
    def get_bounds(self) -> Tuple[List[float], List[float]]:
        """Get bounds (normalized to [0, 1])."""
        return [0.0] * self.dimension, [1.0] * self.dimension
    
    def get_api_config(self) -> Dict[str, Any]:
        """
        Get API configuration for HPO-B search space.
        
        Since HPO-B data is normalized to [0,1], we use continuous parameters.
        """
        api_config = {}
        for i in range(self.dimension):
            api_config[f'x{i}'] = {
                'type': 'real',
                'space': 'linear',
                'range': (0.0, 1.0)
            }
        return api_config


def get_hpob_suite(search_space_ids=None):
    """
    Get a list of HPO-B benchmarks.
    
    Args:
        search_space_ids: List of search space IDs (default: subset)
        
    Returns:
        List of HPOBBenchmark instances
    """
    if search_space_ids is None:
        # Default to a few representative search spaces
        search_space_ids = ['5527', '4796', '5636']
    
    benchmarks = []
    for ss_id in search_space_ids:
        try:
            benchmarks.append(HPOBBenchmark(search_space_id=ss_id))
        except Exception as e:
            print(f"Warning: Could not load HPO-B search space '{ss_id}': {e}")
    
    return benchmarks
