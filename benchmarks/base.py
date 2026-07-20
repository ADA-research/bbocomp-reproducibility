"""
Base class for all benchmark implementations.
Provides a common interface for black-box optimization benchmarks.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import json
import time
from datetime import datetime
from pathlib import Path


class BaseBenchmark(ABC):
    """
    Abstract base class for black-box optimization benchmarks.
    
    All benchmark implementations should inherit from this class and implement
    the required abstract methods.
    """
    
    def __init__(self, 
                 name: str,
                 dimension: int,
                 budget: int = 100,
                 save_results: bool = True,
                 results_dir: str = "results",
                 **kwargs):
        """
        Initialize benchmark.

        Args:
            name: Name of the benchmark instance
            dimension: Dimensionality of the search space
            budget: Number of function evaluations allowed
            save_results: Whether to save results to disk
            results_dir: Directory to save results
            **kwargs: Additional arguments (ignored by base class)
        """
        self.name = name
        self.dimension = dimension
        self.budget = budget
        self.save_results = save_results
        self.results_dir = Path(results_dir)
        
        # Tracking
        self.evaluations = []
        self.observations = []
        self.timestamps = []
        self.num_evaluations = 0
        self.start_time = None
        self.best_value = float('inf')
        self.best_solution = None
        
        # Create results directory
        if self.save_results:
            self.results_dir.mkdir(parents=True, exist_ok=True)
    
    @abstractmethod
    def evaluate(self, x: List[float]) -> float:
        """
        Evaluate the objective function at point x.
        
        Args:
            x: Point to evaluate (list or array of length self.dimension)
            
        Returns:
            Objective value (to be minimized)
        """
        pass
    
    @abstractmethod
    def get_bounds(self) -> Tuple[List[float], List[float]]:
        """
        Get bounds for the search space.
        
        Returns:
            Tuple of (lower_bounds, upper_bounds)
        """
        pass
    
    @abstractmethod
    def get_api_config(self) -> Dict[str, Any]:
        """
        Get API configuration for the benchmark in bayesmark format.
        
        Returns:
            Dictionary with parameter specifications
        """
        pass
    
    def evaluate_and_track(self, x: List[float]) -> float:
        """
        Evaluate function and track the result.
        
        Args:
            x: Point to evaluate
            
        Returns:
            Objective value
        """
        if self.start_time is None:
            self.start_time = time.time()
        
        # Evaluate
        value = self.evaluate(x)
        
        # Track
        self.num_evaluations += 1
        self.evaluations.append(np.array(x).tolist())
        self.observations.append(float(value))
        self.timestamps.append(time.time() - self.start_time)
        
        # Update best
        if value < self.best_value:
            self.best_value = value
            self.best_solution = np.array(x).copy()
        
        return value
    
    def reset(self):
        """Reset benchmark state."""
        self.evaluations = []
        self.observations = []
        self.timestamps = []
        self.num_evaluations = 0
        self.start_time = None
        self.best_value = float('inf')
        self.best_solution = None
    
    def get_results(self) -> Dict[str, Any]:
        """
        Get results dictionary.
        
        Returns:
            Dictionary with benchmark results
        """
        return {
            'benchmark': self.name,
            'dimension': self.dimension,
            'budget': self.budget,
            'num_evaluations': self.num_evaluations,
            'best_value': float(self.best_value),
            'best_solution': self.best_solution.tolist() if self.best_solution is not None else None,
            'evaluations': self.evaluations,
            'observations': self.observations,
            'timestamps': self.timestamps,
            'total_time': self.timestamps[-1] if self.timestamps else 0
        }
    
    def save(self, optimizer_name: str = "unknown"):
        """
        Save results to JSON file.
        
        Args:
            optimizer_name: Name of the optimizer used
        """
        if not self.save_results:
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.name}_{optimizer_name}_{timestamp}.json"
        filepath = self.results_dir / filename
        
        results = self.get_results()
        results['optimizer'] = optimizer_name
        results['timestamp'] = timestamp
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to: {filepath}")
        return filepath
    
    def get_progress_summary(self) -> str:
        """Get a summary of optimization progress."""
        if self.num_evaluations == 0:
            return "No evaluations yet."
        
        progress = f"""
Benchmark: {self.name}
Evaluations: {self.num_evaluations}/{self.budget}
Best value: {self.best_value:.6f}
Time elapsed: {self.timestamps[-1]:.2f}s
"""
        return progress
    
    def is_budget_exhausted(self) -> bool:
        """Check if evaluation budget is exhausted."""
        return self.num_evaluations >= self.budget
