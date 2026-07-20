"""
LCBench (Learning Curve Benchmark)
Tabular benchmark with learning curves for hyperparameter optimization

Note: This is a synthetic implementation for testing.
For real LCBench data, download from https://github.com/automl/LCBench
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from .base import BaseBenchmark

# LCBench synthetic implementation enabled for testing
LCBENCH_AVAILABLE = True


class LCBenchBenchmark(BaseBenchmark):
    """
    LCBench: Learning curve benchmark for hyperparameter optimization.
    
    Features:
    - 35 datasets from OpenML
    - PyTorch neural networks
    - Learning curves (performance at different epochs)
    - Pre-computed results (fast queries)
    """
    
    # Available datasets
    DATASETS = [
        'adult', 'airlines', 'albert', 'amazon_commerce_reviews',
        'APSFailure', 'bank-marketing', 'blood-transfusion-service-center',
        'car', 'christine', 'cnae-9', 'connect-4', 'covertype',
        'credit-g', 'dionis', 'fabert', 'fashion-mnist', 'helena',
        'higgs', 'jannis', 'jasmine', 'jungle_chess_2pcs_raw_endgame_complete',
        'kc1', 'kr-vs-kp', 'mfeat-factors', 'MiniBooNE', 'nomao',
        'numerai28.6', 'phoneme', 'segment', 'shuttle', 'sylvine',
        'vehicle', 'volkert', 'Australian', 'car'
    ]
    
    def __init__(self,
                 dataset: str = 'adult',
                 epoch: int = 52,
                 budget: int = 50,
                 **kwargs):
        """
        Initialize LCBench benchmark.
        
        Args:
            dataset: Dataset name from OpenML
            epoch: Evaluation epoch (1-52)
            budget: Number of configurations to evaluate
            **kwargs: Additional arguments for BaseBenchmark
        """
        # LCBench data is not available as pip package, use synthetic surrogate
        
        self.dataset_name = dataset
        self.epoch = epoch
        
        # LCBench has 6 hyperparameters for neural networks:
        # batch_size, learning_rate, momentum, weight_decay, num_layers, max_units
        dimension = 6
        
        name = f"lcbench_{dataset}_ep{epoch}"
        super().__init__(name=name, dimension=dimension, budget=budget, **kwargs)
        
        # Create synthetic surrogate
        self._init_surrogate()
    
    def _init_surrogate(self):
        """Initialize synthetic surrogate for LCBench."""
        # Set random seed based on dataset name for reproducibility
        seed = sum(ord(c) for c in self.dataset_name) % 10000
        self.rng = np.random.RandomState(seed)
        
        # Create synthetic "optimal" hyperparameters
        self.optimal_config = {
            'batch_size': self.rng.randint(16, 128),
            'learning_rate': 10 ** self.rng.uniform(-4, -1),
            'momentum': self.rng.uniform(0.5, 0.99),
            'weight_decay': 10 ** self.rng.uniform(-6, -2),
            'num_layers': self.rng.randint(1, 5),
            'max_units': self.rng.randint(64, 512)
        }
        
        # Suppress print to avoid polluting JSON stream
        # print(f"LCBench surrogate initialized for dataset '{self.dataset_name}' (synthetic)")
    
    def evaluate(self, x: List[float]) -> float:
        """
        Evaluate neural network configuration using synthetic surrogate.
        
        Args:
            x: Configuration vector with actual parameter values
            
        Returns:
            Validation error (to minimize)
        """
        # x is already in actual values from the optimizer
        # Convert list to config dict
        param_names = list(self.get_api_config().keys())
        config = {}
        for i, name in enumerate(param_names):
            if i < len(x):
                value = x[i]
                # Convert string categorical values to numeric
                if name in ['batch_size', 'max_units'] and isinstance(value, str):
                    value = float(value)
                config[name] = value
        
        # Compute distance from optimal configuration
        distance = 0.0
        
        # Batch size distance (log scale)
        bs_actual = float(config.get('batch_size', 64))
        distance += (np.log(max(1, bs_actual)) - np.log(self.optimal_config['batch_size'])) ** 2
        
        # Learning rate distance (log scale)
        lr_actual = float(config.get('learning_rate', 0.001))
        distance += (np.log(max(1e-6, lr_actual)) - np.log(self.optimal_config['learning_rate'])) ** 2 * 2
        
        # Momentum distance
        mom_actual = float(config.get('momentum', 0.9))
        distance += (mom_actual - self.optimal_config['momentum']) ** 2
        
        # Weight decay distance (log scale)
        wd_actual = float(config.get('weight_decay', 0.0001))
        distance += (np.log(max(1e-7, wd_actual)) - np.log(self.optimal_config['weight_decay'])) ** 2
        
        # Num layers distance
        nl_actual = int(config.get('num_layers', 3))
        distance += ((nl_actual - self.optimal_config['num_layers']) / 5.0) ** 2
        
        # Max units distance
        mu_actual = float(config.get('max_units', 256))
        distance += ((mu_actual - self.optimal_config['max_units']) / 512.0) ** 2
        
        # Base error (best possible is ~0.05) + distance penalty
        base_error = 0.05
        error = base_error + 0.3 * distance
        
        # Add noise to create variance and prevent constant outputs that break Bayesian optimizers
        noise = self.rng.normal(0, 0.02)
        error_with_noise = error + noise
        
        # Don't clamp - let bad configurations return values > 1.0 to maintain gradient information
        # This is realistic: terribly configured neural networks can have arbitrarily bad performance
        return float(max(0.0, error_with_noise))
    
    def _x_to_config(self, x: List[float]) -> Dict[str, Any]:
        """
        Convert parameter vector to LCBench configuration.
        
        LCBench hyperparameters:
        - batch_size: {16, 32, 64, 128, 256, 512}
        - learning_rate: log scale [1e-4, 1e-1]
        - momentum: [0.1, 0.99]
        - weight_decay: log scale [1e-5, 1e-1]
        - num_layers: {1, 2, 3, 4, 5}
        - max_units: {64, 128, 256, 512}
        """
        config = {}
        
        if len(x) >= 6:
            # batch_size (categorical)
            batch_sizes = [16, 32, 64, 128, 256, 512]
            idx = int(x[0] * len(batch_sizes))
            idx = min(idx, len(batch_sizes) - 1)
            config['batch_size'] = batch_sizes[idx]
            
            # learning_rate (log scale)
            config['learning_rate'] = 1e-4 * (1e3 ** x[1])  # [1e-4, 1e-1]
            
            # momentum (linear)
            config['momentum'] = 0.1 + 0.89 * x[2]  # [0.1, 0.99]
            
            # weight_decay (log scale)
            config['weight_decay'] = 1e-5 * (1e4 ** x[3])  # [1e-5, 1e-1]
            
            # num_layers (categorical)
            num_layers_opts = [1, 2, 3, 4, 5]
            idx = int(x[4] * len(num_layers_opts))
            idx = min(idx, len(num_layers_opts) - 1)
            config['num_layers'] = num_layers_opts[idx]
            
            # max_units (categorical)
            max_units_opts = [64, 128, 256, 512]
            idx = int(x[5] * len(max_units_opts))
            idx = min(idx, len(max_units_opts) - 1)
            config['max_units'] = max_units_opts[idx]
        
        return config
    
    def get_bounds(self) -> Tuple[List[float], List[float]]:
        """Get bounds for parameters."""
        # Return actual bounds for continuous params, for categorical use range [min, max] of values
        return (
            [16, 1e-4, 0.1, 1e-5, 1, 64],  # lower bounds
            [512, 1e-1, 0.99, 1e-1, 5, 512]  # upper bounds
        )
    
    def get_api_config(self) -> Dict[str, Any]:
        """Get API configuration."""
        return {
            'batch_size': {
                'type': 'cat',
                'values': ['16', '32', '64', '128', '256', '512']  # String categories for compatibility
            },
            'learning_rate': {
                'type': 'real',
                'space': 'log',
                'range': (1e-4, 1e-1)
            },
            'momentum': {
                'type': 'real',
                'space': 'linear',
                'range': (0.1, 0.99)
            },
            'weight_decay': {
                'type': 'real',
                'space': 'log',
                'range': (1e-5, 1e-1)
            },
            'num_layers': {
                'type': 'int',
                'space': 'linear',
                'range': (1, 5)
            },
            'max_units': {
                'type': 'cat',
                'values': ['64', '128', '256', '512']  # String categories for compatibility
            }
        }


def get_lcbench_suite(datasets=None, epochs=None):
    """
    Get a list of LCBench benchmarks.
    
    Args:
        datasets: List of datasets (default: small subset)
        epochs: List of epochs to evaluate at (default: [52])
        
    Returns:
        List of LCBenchBenchmark instances
    """
    if datasets is None:
        datasets = ['adult', 'airlines']  # Small subset
    
    if epochs is None:
        epochs = [52]  # Final epoch
    
    benchmarks = []
    for dataset in datasets:
        for epoch in epochs:
            try:
                benchmarks.append(LCBenchBenchmark(
                    dataset=dataset,
                    epoch=epoch
                ))
            except Exception as e:
                print(f"Warning: Could not load LCBench for {dataset}: {e}")
    
    return benchmarks
