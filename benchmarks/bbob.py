"""
BBOB (Black-Box Optimization Benchmarking) Suite
Uses the COCO (COmparing Continuous Optimizers) platform

Install: pip install coco-experiment
Documentation: https://github.com/numbbo/coco
"""

from typing import List, Tuple, Dict, Any
import numpy as np
from .base import BaseBenchmark

try:
    import cocoex
    COCO_AVAILABLE = True
except ImportError:
    COCO_AVAILABLE = False
    print("Warning: cocoex not available. Install with: pip install coco-experiment")


class BBOBBenchmark(BaseBenchmark):
    """
    BBOB benchmark suite from the COCO platform.
    
    The BBOB suite contains 24 noiseless functions in various dimensions:
    - f1-f5: Separable functions
    - f6-f9: Functions with low or moderate conditioning
    - f10-f14: Functions with high conditioning and unimodal
    - f15-f19: Multi-modal functions with adequate global structure
    - f20-f24: Multi-modal functions with weak global structure
    """
    
    def __init__(self,
                 function_id: int = 1,
                 dimension: int = 10,
                 instance: int = 1,
                 budget: int = None,
                 **kwargs):
        """
        Initialize BBOB benchmark.
        
        Args:
            function_id: BBOB function ID (1-24)
            dimension: Problem dimension (2, 3, 5, 10, 20, 40)
            instance: Problem instance (1-15)
            budget: Evaluation budget (default: 100*dimension)
            **kwargs: Additional arguments for BaseBenchmark
        """
        if not COCO_AVAILABLE:
            raise ImportError("COCO not available. Install with: pip install coco-experiment")
        
        if function_id < 1 or function_id > 24:
            raise ValueError(f"Invalid function_id: {function_id}. Must be 1-24")
        
        if budget is None:
            budget = 100 * dimension
        
        name = f"bbob_f{function_id}_d{dimension}_i{instance}"
        super().__init__(name=name, dimension=dimension, budget=budget, **kwargs)
        
        self.function_id = function_id
        self.instance = instance
        
        # Create COCO problem
        suite_name = f"bbob"
        
        # Use suite filters to isolate exactly one problem
        suite_options = f"function_indices:{function_id} dimensions:{dimension} instance_indices:{instance}"
        
        try:
            suite = cocoex.Suite(suite_name, "", suite_options)
            # The suite should contain exactly one problem
            self.problem = next(iter(suite))
        except StopIteration:
            raise RuntimeError(f"BBOB problem not found with options: {suite_options}")
        except Exception as e:
            raise RuntimeError(f"Failed to create BBOB problem with options {suite_options}: {e}")
    
    def evaluate(self, x: List[float]) -> float:
        """Evaluate BBOB function."""
        x = np.array(x, dtype=float)
        if len(x) != self.dimension:
            raise ValueError(f"Expected {self.dimension} dimensions, got {len(x)}")
        
        return float(self.problem(x))
    
    def get_bounds(self) -> Tuple[List[float], List[float]]:
        """Get search space bounds."""
        lower = self.problem.lower_bounds
        upper = self.problem.upper_bounds
        return lower.tolist(), upper.tolist()
    
    def get_api_config(self) -> Dict[str, Any]:
        """Get API configuration."""
        lower, upper = self.get_bounds()
        api_config = {}
        for i in range(self.dimension):
            api_config[f'x{i}'] = {
                'type': 'real',
                'space': 'linear',
                'range': (float(lower[i]), float(upper[i]))
            }
        return api_config
    
    def get_function_info(self) -> Dict[str, Any]:
        """Get information about the BBOB function."""
        return {
            'function_id': self.function_id,
            'dimension': self.dimension,
            'instance': self.instance,
            'name': self.problem.name if hasattr(self.problem, 'name') else f"f{self.function_id}",
            'evaluations_done': self.problem.evaluations if hasattr(self.problem, 'evaluations') else 0
        }


# Convenience functions for common BBOB setups
def get_bbob_suite(dimensions=[2, 5, 10], function_ids=None, instances=[1]):
    """
    Get a list of BBOB benchmarks for systematic evaluation.
    
    Args:
        dimensions: List of dimensions to test
        function_ids: List of function IDs (default: all 24)
        instances: List of instances to test
        
    Returns:
        List of BBOBBenchmark instances
    """
    if function_ids is None:
        function_ids = list(range(1, 25))  # All 24 functions
    
    benchmarks = []
    for dim in dimensions:
        for fid in function_ids:
            for inst in instances:
                benchmarks.append(BBOBBenchmark(
                    function_id=fid,
                    dimension=dim,
                    instance=inst
                ))
    
    return benchmarks


# Function categories for selective testing
BBOB_SEPARABLE = [1, 2, 3, 4, 5]
BBOB_LOW_COND = [6, 7, 8, 9]
BBOB_HIGH_COND = [10, 11, 12, 13, 14]
BBOB_MULTIMODAL_GOOD = [15, 16, 17, 18, 19]
BBOB_MULTIMODAL_WEAK = [20, 21, 22, 23, 24]
