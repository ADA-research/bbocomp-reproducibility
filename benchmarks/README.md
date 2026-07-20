# Black-Box Optimization Benchmark Suite

A comprehensive and modular benchmark suite for evaluating black-box optimization algorithms. Each benchmark type is implemented as a separate module with a consistent interface.

## Supported Benchmarks

### 1. BBOB (Black-Box Optimization Benchmarking)
- **Source**: COCO Platform
- **Install**: `pip install coco-experiment`
- **Features**: 24 noiseless functions, multiple dimensions
- **Categories**: Separable, low/high conditioning, multi-modal
- **Usage**: Standard benchmark for continuous optimization

```python
from benchmarks import BBOBBenchmark
bench = BBOBBenchmark(function_id=1, dimension=10, budget=100)
```

### 2. Bayesmark
- **Install**: `pip install bayesmark`
- **Features**: ML hyperparameter tuning on real datasets
- **Models**: SVM, DT, MLP, AdaBoost, RandomForest, kNN, Linear
- **Datasets**: iris, wine, digits, breast, diabetes
- **Usage**: Realistic ML tuning scenarios

```python
from benchmarks import BayesmarkBenchmark
bench = BayesmarkBenchmark(model='SVM', dataset='iris', budget=50)
```

### 3. LCBench (Learning Curve Benchmark)
- **Install**: `pip install lcbench`
- **Features**: Pre-computed neural network training curves
- **Datasets**: 35 OpenML datasets
- **Usage**: Fast HPO without actual training

```python
from benchmarks import LCBenchBenchmark
bench = LCBenchBenchmark(dataset='adult', epoch=52, budget=50)
```

### 4. HPO-B
- **Install**: `pip install hpob-handler`
- **Features**: Large-scale tabular benchmark
- **Data**: Pre-computed results from real HPO tasks
- **Usage**: Fast, reproducible HPO evaluation

```python
from benchmarks import HPOBBenchmark
bench = HPOBBenchmark(search_space_id='5527', budget=50)
```

### 5. MechBench (Mechanical Engineering)
- **Install**: No extra dependencies
- **Features**: Real-world engineering design problems
- **Problems**: Welded beam, pressure vessel, spring, gear train
- **Usage**: Constrained optimization with physical constraints

```python
from benchmarks import MechBenchBenchmark
bench = MechBenchBenchmark(problem='welded_beam', budget=100)
```

## Quick Start

### Using the Unified Runner

```bash
# Run BBOB with TuRBO
python run_benchmark.py bbob \
    --optimizer-path turbo_bbo/optimizer.py \
    --optimizer-class TurboOptimizer \
    --function-id 1 --dimension 10 --budget 100

# Run Bayesmark with HEBO
python run_benchmark.py bayesmark \
    --optimizer-path hebo_bbo/submission/optimizer.py \
    --optimizer-class HEBOOptimizer \
    --model SVM --dataset iris --budget 50

# Run MechBench with Optuna
python run_benchmark.py mechbench \
    --optimizer-path optuna_bbo/submissions/mksturbo/optimizer.py \
    --optimizer-class OptunaOptimizer \
    --problem welded_beam --budget 100
```

### Using Python API

```python
from benchmarks import get_benchmark

# Create benchmark
benchmark = get_benchmark('bbob', function_id=1, dimension=10, budget=100)

# Get configuration
api_config = benchmark.get_api_config()
lower, upper = benchmark.get_bounds()

# Optimization loop
for i in range(benchmark.budget):
    # Your optimizer suggests points
    x = your_optimizer.suggest()
    
    # Evaluate and track
    value = benchmark.evaluate_and_track(x)
    
    # Update optimizer
    your_optimizer.observe(x, value)

# Get results
results = benchmark.get_results()
benchmark.save(optimizer_name='MyOptimizer')
```

## Architecture

### Base Interface

All benchmarks inherit from `BaseBenchmark` and implement:

- `evaluate(x)`: Evaluate objective function
- `get_bounds()`: Get search space bounds
- `get_api_config()`: Get parameter specifications
- `evaluate_and_track(x)`: Evaluate and log results
- `save(optimizer_name)`: Save results to JSON

### Directory Structure

```
benchmarks/
├── __init__.py          # Main exports and factory
├── base.py              # Base benchmark class
├── bbob.py              # BBOB implementation
├── bayesmark_wrapper.py # Bayesmark implementation
├── lcbench.py           # LCBench implementation
├── hpob.py              # HPO-B implementation
├── hpob_handler_lib.py  # HPO-B data handler
├── mechbench.py         # MechBench implementation
├── service.py           # Benchmark subprocess service
└── requirements.txt     # Dependencies
```

## Features

### Consistent Interface
- All benchmarks share the same API
- Easy to switch between benchmarks
- Modular design for extensibility

### Automatic Tracking
- All evaluations are logged
- Best solution tracking
- Timing information
- Progress monitoring

### Result Management
- JSON output format
- Timestamped filenames
- Organized in results/ directory
- Easy analysis and comparison

### Error Handling
- Graceful fallbacks for missing dependencies
- Clear error messages
- Constraint violation handling (MechBench)

## Installation

### Minimal (MechBench only)
```bash
# No extra dependencies needed
python run_benchmark.py mechbench --help
```

### Full Installation
```bash
# Install all benchmark dependencies
pip install coco-experiment bayesmark scikit-learn xgboost
```

### Selective Installation
```bash
# Install specific benchmarks
pip install coco-experiment              # BBOB
pip install bayesmark scikit-learn       # Bayesmark
```

## Benchmark Comparison

| Benchmark   | Type         | Speed    | Realism | Dimensions | Notes                          |
|-------------|--------------|----------|---------|------------|--------------------------------|
| BBOB        | Synthetic    | Fast     | Low     | 2-40       | Standard continuous benchmark  |
| Bayesmark   | Real ML      | Slow     | Very High| 2-6       | Actual sklearn training        |
| LCBench     | Tabular      | Very Fast| High    | 6          | Pre-computed NN training       |
| HPO-B       | Tabular      | Very Fast| High    | Varies     | Large-scale, diverse tasks     |
| MechBench   | Analytical   | Fast     | High    | 3-4        | Engineering with constraints   |

## Results Format

Results are saved as JSON files in the `results/` directory:

```json
{
  "benchmark": "bbob_f1_d10_i1",
  "optimizer": "TurboOptimizer",
  "dimension": 10,
  "budget": 100,
  "num_evaluations": 100,
  "best_value": 0.001234,
  "best_solution": [0.1, -0.2, ...],
  "total_time": 12.34,
  "timestamp": "20260126_143022",
  "evaluations": [[...], [...]],
  "observations": [1.23, 0.98, ...],
  "timestamps": [0.01, 0.02, ...]
}
```

## Adding New Benchmarks

1. Create new file `benchmarks/your_benchmark.py`
2. Inherit from `BaseBenchmark`
3. Implement required methods
4. Add to `benchmarks/__init__.py`

Example:
```python
from .base import BaseBenchmark

class YourBenchmark(BaseBenchmark):
    def __init__(self, **kwargs):
        super().__init__(name="your_bench", dimension=5, **kwargs)
    
    def evaluate(self, x):
        return sum(xi**2 for xi in x)
    
    def get_bounds(self):
        return [-5]*self.dimension, [5]*self.dimension
    
    def get_api_config(self):
        return {f'x{i}': {'type': 'real', 'space': 'linear', 
                'range': (-5, 5)} for i in range(self.dimension)}
```

## Citation

If you use these benchmarks, please cite the original papers:

- **BBOB**: Hansen et al. "COCO: A Platform for Comparing Continuous Optimizers"
- **YAHPO**: Pfisterer et al. "YAHPO Gym"
- **HPOBench**: Eggensperger et al. "HPOBench"
- **Bayesmark**: Turner et al. "Bayesmark"
- **LCBench**: Zimmer et al. "Learning Curve Benchmark"
- **HPO-B**: Arango et al. "HPO-B"

## License

See individual benchmark licenses for specific terms.
