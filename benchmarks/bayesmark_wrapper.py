"""
Bayesmark Benchmark Suite
Machine Learning hyperparameter optimization benchmark

Install: pip install bayesmark
Documentation: https://github.com/uber/bayesmark
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from .base import BaseBenchmark

try:
    # from bayesmark.experiment import experiment_main
    from bayesmark.space import JointSpace
    BAYESMARK_AVAILABLE = True
except ImportError as e:
    import sys
    sys.stderr.write(f"Bayesmark import failed: {e}\n")
    BAYESMARK_AVAILABLE = False
    print("Warning: bayesmark not available. Install with: pip install bayesmark")


class BayesmarkBenchmark(BaseBenchmark):
    """
    Bayesmark benchmark for ML hyperparameter optimization.
    
    Benchmarks ML models on real datasets:
    - Models: SVM, DT (Decision Tree), MLP-sgd, ada, RF (Random Forest), kNN, linear
    - Datasets: iris, wine, digits, breast, boston, diabetes
    - Metrics: neg_mean_squared_error, accuracy, etc.
    """
    
    # Available models and datasets
    MODELS = ['SVM', 'DT', 'MLP-sgd', 'ada', 'RF', 'kNN', 'linear']
    DATASETS = ['iris', 'wine', 'digits', 'breast', 'diabetes']
    
    # Model search spaces (from bayesmark)
    SEARCH_SPACES = {
        'SVM': {
            'C': {'type': 'real', 'space': 'log', 'range': (0.1, 100)},
            'gamma': {'type': 'real', 'space': 'log', 'range': (0.0001, 1)},
        },
        'DT': {
            'max_depth': {'type': 'int', 'space': 'linear', 'range': (1, 15)},
            'min_samples_split': {'type': 'int', 'space': 'linear', 'range': (2, 20)},
        },
        'MLP-sgd': {
            'hidden_layer_sizes': {'type': 'int', 'space': 'linear', 'range': (10, 100)},
            'alpha': {'type': 'real', 'space': 'log', 'range': (1e-5, 1)},
            'learning_rate_init': {'type': 'real', 'space': 'log', 'range': (1e-5, 1)},
        },
        'ada': {
            'n_estimators': {'type': 'int', 'space': 'linear', 'range': (10, 100)},
            'learning_rate': {'type': 'real', 'space': 'log', 'range': (0.01, 2)},
        },
        'RF': {
            'n_estimators': {'type': 'int', 'space': 'linear', 'range': (10, 100)},
            'max_depth': {'type': 'int', 'space': 'linear', 'range': (1, 15)},
            'min_samples_split': {'type': 'int', 'space': 'linear', 'range': (2, 20)},
        },
        'kNN': {
            'n_neighbors': {'type': 'int', 'space': 'linear', 'range': (1, 25)},
        },
        'linear': {
            'alpha': {'type': 'real', 'space': 'log', 'range': (1e-5, 1)},
        }
    }
    
    def __init__(self,
                 model: str = 'SVM',
                 dataset: str = 'iris',
                 metric: str = 'accuracy',
                 budget: int = 50,
                 **kwargs):
        """
        Initialize Bayesmark benchmark.
        
        Args:
            model: ML model to tune ('SVM', 'DT', 'MLP-sgd', 'ada', 'RF', 'kNN', 'linear')
            dataset: Dataset to use ('iris', 'wine', 'digits', 'breast', 'diabetes')
            metric: Performance metric to optimize
            budget: Number of configurations to evaluate
            **kwargs: Additional arguments for BaseBenchmark
        """
        if not BAYESMARK_AVAILABLE:
            raise ImportError("bayesmark not available. Install with: pip install bayesmark")
        
        if model not in self.MODELS:
            raise ValueError(f"Unknown model: {model}. Available: {self.MODELS}")
        
        if dataset not in self.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset}. Available: {self.DATASETS}")
        
        self.model = model
        self.dataset = dataset
        self.metric = metric
        
        # Get search space
        if model not in self.SEARCH_SPACES:
            raise ValueError(f"No search space defined for model: {model}")
        
        self.search_space = self.SEARCH_SPACES[model]
        dimension = len(self.search_space)
        
        name = f"bayesmark_{model}_{dataset}"
        super().__init__(name=name, dimension=dimension, budget=budget, **kwargs)
        
        # This is a placeholder - actual evaluation requires sklearn integration
        self._setup_evaluator()
    
    def _setup_evaluator(self):
        """Setup the ML model evaluator as pure black-box."""
        # Import sklearn components
        try:
            from sklearn.model_selection import cross_val_score
            from sklearn import datasets
            self.cross_val_score = cross_val_score
            self.sklearn_datasets = datasets
        except ImportError:
            raise ImportError("scikit-learn required for Bayesmark. Install with: pip install scikit-learn")
        
        # Load dataset
        if self.dataset == 'iris':
            data = self.sklearn_datasets.load_iris()
        elif self.dataset == 'wine':
            data = self.sklearn_datasets.load_wine()
        elif self.dataset == 'digits':
            data = self.sklearn_datasets.load_digits()
        elif self.dataset == 'breast':
            data = self.sklearn_datasets.load_breast_cancer()
        elif self.dataset == 'diabetes':
            data = self.sklearn_datasets.load_diabetes()
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")
        
        # BLACK-BOX: Optimizer just calls evaluate() and gets a score
        # No knowledge of internal data, splits, or implementation
        self.X = data.data
        self.y = data.target
    
    def evaluate(self, x: List[float]) -> float:
        """
        Evaluate ML model with given hyperparameters.
        
        BLACK-BOX: Optimizer calls this function and gets a score back.
        No knowledge of internal implementation, data, or evaluation method.
        
        Args:
            x: Hyperparameter configuration (real values from optimizer)
            
        Returns:
            Negative performance (to minimize)
        """
        # Convert x to hyperparameter dict
        params = self._x_to_params(x)
        
        # Get model
        model = self._get_model(params)
        
        # BLACK-BOX: Evaluate and return score
        # Optimizer doesn't know we're using CV or what data we have
        try:
            scores = self.cross_val_score(model, self.X, self.y, cv=3, scoring=self.metric)
            score = np.mean(scores)
            # Return negative score for minimization
            return -float(score)
        except Exception as e:
            return 1000.0  # Large penalty for failed evaluations
    
    def _x_to_params(self, x: List[float]) -> Dict[str, Any]:
        """Convert parameter vector to hyperparameter dictionary."""
        params = {}
        param_names = list(self.search_space.keys())
        
        for i, name in enumerate(param_names):
            if i >= len(x):
                break
            
            value = x[i]
            spec = self.search_space[name]
            
            if spec['type'] == 'int':
                params[name] = int(round(value))
            else:
                params[name] = float(value)
        
        return params

    def _get_model(self, params: Dict[str, Any]):
        """Get sklearn model with given parameters."""
        from sklearn.svm import SVC
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.neural_network import MLPClassifier
        from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.linear_model import LogisticRegression
        
        if self.model == 'SVM':
            return SVC(**params, random_state=42)
        elif self.model == 'DT':
            return DecisionTreeClassifier(**params, random_state=42)
        elif self.model == 'MLP-sgd':
            return MLPClassifier(**params, random_state=42, max_iter=1000)
        elif self.model == 'ada':
            return AdaBoostClassifier(**params, random_state=42)
        elif self.model == 'RF':
            return RandomForestClassifier(**params, random_state=42)
        elif self.model == 'kNN':
            return KNeighborsClassifier(**params)
        elif self.model == 'linear':
            return LogisticRegression(**params, random_state=42, max_iter=1000)
    
    def get_bounds(self) -> Tuple[List[float], List[float]]:
        """Get bounds from search space."""
        lower = []
        upper = []
        for name, spec in self.search_space.items():
             r = spec['range']
             lower.append(float(r[0]))
             upper.append(float(r[1]))
        return lower, upper
    
    def get_api_config(self) -> Dict[str, Any]:
        """Get API configuration in bayesmark format."""
        return self.search_space.copy()


def get_bayesmark_suite(models=None, datasets=None):
    """
    Get a list of Bayesmark benchmarks for systematic evaluation.
    
    Args:
        models: List of models to benchmark (default: all)
        datasets: List of datasets to use (default: small subset)
        
    Returns:
        List of BayesmarkBenchmark instances
    """
    if models is None:
        models = ['SVM', 'DT', 'RF']  # Subset for quick testing
    
    if datasets is None:
        datasets = ['iris', 'wine']  # Small datasets
    
    benchmarks = []
    for model in models:
        for dataset in datasets:
            benchmarks.append(BayesmarkBenchmark(
                model=model,
                dataset=dataset
            ))
    
    return benchmarks
