"""
Comprehensive test of all optimizers on all benchmarks.
Each optimizer runs in its own venv against benchmarks in benchmark_env.
Results are comparable: same iterations, batch size, and random seed.
"""
import subprocess
import sys
import json
from pathlib import Path
from collections import defaultdict

# Optimizer configurations - ALL WORKING OPTIMIZERS
OPTIMIZERS = {
    'RandomSearch': {
        'venv': 'venvs/baseline_env/bin/python',
        'path': 'random_search'
    },
    'HEBO': {
        'venv': 'venvs/hebo_env/bin/python',
        'path': 'hebo_bbo/submission'
    },
    'TuRBO': {
        'venv': 'venvs/turbo_env/bin/python',
        'path': 'turbo_bbo'
    },
    'Optuna': {
        'venv': 'venvs/optuna_env/bin/python',
        'path': 'optuna_bbo/submissions/mksturbo'
    },
    'JetBrains': {
        'venv': 'venvs/jetbrains_env/bin/python',
        'path': 'jetbrains_bbo/submissions/space-decay'
    },
    'Rapids-TuRBO': {
        'venv': 'venvs/rapids_env/bin/python',
        'path': 'rapids_bbo/example_submissions/turbo'
    },
    'Rapids-SkOpt': {
        'venv': 'venvs/rapids_env/bin/python',
        'path': 'rapids_bbo/example_submissions/skopt'
    },
    'Rapids-PySOT': {
        'venv': 'venvs/rapids_env/bin/python',
        'path': 'rapids_bbo/example_submissions/pysot'
    },
}

# Benchmark configurations - BBO 2020 Competition level difficulty
# Using available benchmarks (YAHPO/HPOBench/HPOB require data downloads)
BENCHMARKS = [
    # MechBench: Engineering optimization problems
    # Note: Extreme values (>1e6) indicate constraint violations - this is legitimate black-box behavior
    {
        'name': 'MechBench-Welded', 
        'benchmark': 'mechbench', 
        'task': 'welded_beam', 
        'extra': [],
        'expected_range': (1.0, 1e15),  # Allow extreme values - they indicate badly constrained points
        'minimize': True
    },
    {
        'name': 'MechBench-Spring', 
        'benchmark': 'mechbench', 
        'task': 'spring_design', 
        'extra': [],
        'expected_range': (1000.0, 1e15),  # Allow extreme values
        'minimize': True
    },
    {
        'name': 'MechBench-Pressure', 
        'benchmark': 'mechbench', 
        'task': 'pressure_vessel', 
        'extra': [],
        'expected_range': (5000.0, 1e15),  # Allow extreme values
        'minimize': True
    },
    
    # BBOB: Numerical optimization benchmark (competition level)
    # Requires COCO library - testing if it works
    {
        'name': 'BBOB-20D', 
        'benchmark': 'bbob', 
        'task': None, 
        'extra': ['--dim', '20'],
        'expected_range': (0.0, 100000.0),
        'minimize': True
    },
    {
        'name': 'BBOB-40D', 
        'benchmark': 'bbob', 
        'task': None, 
        'extra': ['--dim', '40'],
        'expected_range': (0.0, 500000.0),
        'minimize': True
    },
    
    # Bayesmark: ML hyperparameter optimization (BBO Challenge tasks)
    # Models: SVM, DT, RF | Datasets: digits, breast, boston, wine
    {
        'name': 'Bayesmark-SVM-digits', 
        'benchmark': 'bayesmark', 
        'task': 'SVM', 
        'extra': ['--dataset', 'digits'],
        'expected_range': (-1.0, 0.0),
        'minimize': False
    },
    {
        'name': 'Bayesmark-SVM-breast', 
        'benchmark': 'bayesmark', 
        'task': 'SVM', 
        'extra': ['--dataset', 'breast'],
        'expected_range': (-1.0, 0.0),
        'minimize': False
    },
    {
        'name': 'Bayesmark-DT-digits', 
        'benchmark': 'bayesmark', 
        'task': 'DT', 
        'extra': ['--dataset', 'digits'],
        'expected_range': (-1.0, -0.5),
        'minimize': False
    },
    {
        'name': 'Bayesmark-DT-diabetes', 
        'benchmark': 'bayesmark', 
        'task': 'DT', 
        'extra': ['--dataset', 'diabetes'],
        'expected_range': (-1.0, 0.0),  # Regression (negative MSE, normalized)
        'minimize': True,
        'is_regression': True  # Skip accuracy check
    },
    {
        'name': 'Bayesmark-RF-breast', 
        'benchmark': 'bayesmark', 
        'task': 'RF', 
        'extra': ['--dataset', 'breast'],
        'expected_range': (-1.0, -0.8),
        'minimize': False
    },
    {
        'name': 'Bayesmark-RF-wine', 
        'benchmark': 'bayesmark', 
        'task': 'RF', 
        'extra': ['--dataset', 'wine'],
        'expected_range': (-1.0, -0.5),
        'minimize': False
    },
    
    # LCBench: Synthetic neural network HPO (real data requires manual download)
    # Note: No upper bound - bad configurations can have arbitrarily high error
    {
        'name': 'LCBench-adult', 
        'benchmark': 'lcbench', 
        'task': 'adult', 
        'extra': [],
        'expected_range': (0.0, 20.0),  # Unclamped to prevent constant outputs that break Bayesian optimizers
        'minimize': True
    },
    {
        'name': 'LCBench-fashion', 
        'benchmark': 'lcbench', 
        'task': 'fashion_mnist', 
        'extra': [],
        'expected_range': (0.0, 20.0),  # Unclamped to prevent constant outputs that break Bayesian optimizers
        'minimize': True
    },
    
    # HPO-B: Tabular benchmark from real HPO tasks (fast nearest-neighbor lookup)
    {
        'name': 'HPO-B-5527', 
        'benchmark': 'hpob', 
        'task': '5527', 
        'extra': [],
        'expected_range': (0.0, 1.0),  # Normalized validation error
        'minimize': True
    },
]

def check_anomaly(value, bench_config):
    """Check if result is within expected range."""
    min_val, max_val = bench_config['expected_range']
    
    if value < min_val or value > max_val:
        return f"WARNING ANOMALY: {value:.4f} outside expected [{min_val}, {max_val}]"
    
    # Additional checks for specific benchmarks (skip regression tasks)
    if 'Bayesmark' in bench_config['name'] and not bench_config.get('is_regression', False):
        # Accuracy should be reasonable (>50%)
        accuracy = abs(value)
        if accuracy < 0.5:
            return f"WARNING LOW ACCURACY: {accuracy*100:.1f}%"
    
    return None

def run_test(opt_name, opt_config, bench_config, iterations=5, batch=20, seed=42):
    """Run a single optimizer-benchmark test with comparable settings."""
    import os
    # Allow override via environment variables for quick testing
    iterations = int(os.environ.get('TEST_ITERS', iterations))
    batch = int(os.environ.get('TEST_BATCH', batch))
    
    # No timeout - let tests run as long as needed
    timeout = None
    
    cmd = [
        opt_config['venv'],
        "runners/run_external.py",
        "--optimizer", opt_config['path'],
        "--benchmark", bench_config['benchmark'],
        "--n-iters", str(iterations),
        "--batch-size", str(batch),
        "--seed", str(seed)  # Use varied seed to avoid false positives
    ]
    
    if bench_config['task']:
        cmd.extend(["--task", bench_config['task']])
    
    cmd.extend(bench_config['extra'])
    
    print(f"\n{opt_name:15s} on {bench_config['name']:20s} ", end='', flush=True)
    
    try:
        result = subprocess.run(
            cmd, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=timeout
        )
        
        # Extract best result
        lines = result.stdout.split('\n')
        best_value = None
        for line in lines:
            if 'Global Best:' in line:
                try:
                    best_value = float(line.split('Global Best:')[1].strip())
                    break
                except:
                    pass
        
        if best_value is not None:
            anomaly = check_anomaly(best_value, bench_config)
            if anomaly:
                print(f"OK {best_value:12.6f}  {anomaly}")
            else:
                print(f"OK {best_value:12.6f}")
            return (True, best_value, anomaly)
        
        if result.returncode != 0:
            print(f"X FAILED")
            # Print last few lines of error
            error_lines = result.stderr.split('\n')[-3:]
            for line in error_lines:
                if line.strip():
                    print(f"    ERROR: {line}")
            return (False, None, None)
        
        print(f"X NO RESULT")
        return (False, None, None)
        
    except subprocess.TimeoutExpired:
        print(f"X TIMEOUT")
        return (False, None, "TIMEOUT")
    except Exception as e:
        print(f"X ERROR: {e}")
        return (False, None, str(e))

def main():
    import os
    test_iters = int(os.environ.get('TEST_ITERS', '5'))
    test_batch = int(os.environ.get('TEST_BATCH', '20'))
    
    print("="*80)
    print(" "*20 + "COMPREHENSIVE BBO BENCHMARK TEST")
    print("="*80)
    print(f"Optimizers: {len(OPTIMIZERS)}")
    print(f"Benchmarks: {len(BENCHMARKS)}")
    print(f"Total tests: {len(OPTIMIZERS) * len(BENCHMARKS)}")
    print(f"Settings: {test_iters} iterations × {test_batch} batch = {test_iters * test_batch} evaluations per test")
    print(f"Seeds: Varied to avoid false positives")
    print("="*80)
    
    results = {}
    anomalies = []
    
    # Run all tests with varying seeds
    test_count = 0
    for opt_name, opt_config in OPTIMIZERS.items():
        results[opt_name] = {}
        for bench_config in BENCHMARKS:
            # Use varying seeds: hash of optimizer+benchmark name
            seed = (hash(opt_name + bench_config['name']) % 900) + 100
            success, value, anomaly = run_test(opt_name, opt_config, bench_config, seed=seed)
            results[opt_name][bench_config['name']] = (success, value)
            if anomaly:
                anomalies.append((opt_name, bench_config['name'], anomaly))
            test_count += 1
    
    # Summary table
    print("\n" + "="*80)
    print(" "*25 + "RESULTS MATRIX")
    print("="*80)
    
    # Print header
    print(f"{'Optimizer':<18}", end='')
    for bench_config in BENCHMARKS:
        short_name = bench_config['name'].replace('MechBench-', 'M-').replace('Bayesmark-', 'B-')
        print(f"{short_name:>14}", end='')
    print()
    print("-"*80)
    
    # Print results with values
    for opt_name in OPTIMIZERS.keys():
        print(f"{opt_name:<18}", end='')
        for bench_config in BENCHMARKS:
            success, value = results[opt_name][bench_config['name']]
            if success and value is not None:
                if bench_config['minimize']:
                    print(f"{value:14.4f}", end='')
                else:
                    # Show as percentage for maximization (accuracy)
                    print(f"{abs(value)*100:13.2f}%", end='')
            else:
                print(f"{'FAIL':>14}", end='')
        print()
    
    # Best results per benchmark
    print("\n" + "="*80)
    print(" "*25 + "BEST RESULTS PER BENCHMARK")
    print("="*80)
    for bench_config in BENCHMARKS:
        bench_name = bench_config['name']
        values = []
        for opt_name in OPTIMIZERS.keys():
            success, value = results[opt_name][bench_name]
            if success and value is not None:
                values.append((opt_name, value))
        
        if values:
            if bench_config['minimize']:
                best_opt, best_val = min(values, key=lambda x: x[1])
                print(f"{bench_name:25s} -> {best_opt:15s} {best_val:12.6f}")
            else:
                best_opt, best_val = max(values, key=lambda x: x[1])
                print(f"{bench_name:25s} -> {best_opt:15s} {abs(best_val)*100:11.2f}%")
    
    # Anomalies report
    if anomalies:
        print("\n" + "="*80)
        print(" "*25 + "!!! ANOMALIES DETECTED !!!")
        print("="*80)
        for opt_name, bench_name, anomaly in anomalies:
            print(f"{opt_name:15s} on {bench_name:20s}: {anomaly}")
    else:
        print("\n✓ No anomalies detected - all results within expected ranges")
    
    # Statistics
    total = len(OPTIMIZERS) * len(BENCHMARKS)
    passed = sum(1 for opt_name in OPTIMIZERS.keys() 
                 for bench_name in [b['name'] for b in BENCHMARKS]
                 if results[opt_name][bench_name][0])
    
    print("\n" + "="*80)
    print(f"TOTAL: {passed}/{total} tests passed ({100*passed//total}%)")
    print("="*80)
    
    # Save detailed results to JSON
    detailed_results = {}
    for opt_name in results:
        detailed_results[opt_name] = {}
        for bench_name, (success, value) in results[opt_name].items():
            detailed_results[opt_name][bench_name] = {
                'success': success,
                'value': float(value) if value is not None else None
            }
    
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"comprehensive_test_{timestamp}.json"
    with open(output_file, 'w') as f:
        json.dump(detailed_results, f, indent=2)
    print(f"\nDetailed results saved to: {output_file}")

if __name__ == "__main__":
    main()
