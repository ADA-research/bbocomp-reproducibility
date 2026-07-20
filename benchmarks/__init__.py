"""
Black-Box Optimization Benchmark Suite

Supported benchmark types:
- BBOB: Black-Box Optimization Benchmarking (COCO)
- Bayesmark: Machine Learning benchmark suite
- LCBench: Learning Curve Benchmark
- HPO-B: Hyperparameter Optimization Benchmark
- MechBench: Mechanical engineering benchmark
"""

from .base import BaseBenchmark
from .bbob import BBOBBenchmark
from .bayesmark_wrapper import BayesmarkBenchmark
from .lcbench import LCBenchBenchmark
from .hpob import HPOBBenchmark
from .mechbench import MechBenchBenchmark

__all__ = [
    'BaseBenchmark',
    'BBOBBenchmark',
    'BayesmarkBenchmark',
    'LCBenchBenchmark',
    'HPOBBenchmark',
    'MechBenchBenchmark',
]

# Benchmark registry
BENCHMARKS = {
    'bbob': BBOBBenchmark,
    'bayesmark': BayesmarkBenchmark,
    'lcbench': LCBenchBenchmark,
    'hpob': HPOBBenchmark,
    'mechbench': MechBenchBenchmark,
}

def get_benchmark(name, **kwargs):
    """
    Factory function to get a benchmark instance.
    
    Args:
        name: Name of the benchmark ('bbob', 'bayesmark', etc.)
        **kwargs: Additional arguments passed to the benchmark constructor
        
    Returns:
        Benchmark instance
        
    Example:
        >>> benchmark = get_benchmark('bbob', function_id=1, dimension=10)
        >>> benchmark.evaluate([0.1, 0.2, ...])
    """
    if name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {name}. Available: {list(BENCHMARKS.keys())}")
    
    return BENCHMARKS[name](**kwargs)
