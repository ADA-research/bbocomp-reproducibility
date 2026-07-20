import sys
import os
import json
import argparse
import subprocess
import importlib.util
import time
from pathlib import Path
import numpy as np

def json_serializer(obj):
    """JSON serializer for numpy types."""
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Type {type(obj)} not serializable")

# Default to the benchmark_env created in project root
# BBOB benchmarks use separate bbob_env with Python 3.8+ and COCO library
project_root = Path(__file__).parent.parent
DEFAULT_BENCHMARK_PYTHON = project_root / "venvs" / "benchmark_env" / "bin" / "python"
BBOB_BENCHMARK_PYTHON = project_root / "venvs" / "bbob_env" / "bin" / "python"

def load_optimizer_class(optimizer_path):
    """Load the optimizer class from the given path (folder or file)."""
    optimizer_path = Path(optimizer_path)
    
    if optimizer_path.is_dir():
        module_path = optimizer_path / "optimizer.py"
    else:
        module_path = optimizer_path

    if not module_path.exists():
        raise FileNotFoundError(f"Optimizer not found at {module_path}")

    # Add directory to sys.path so imports work
    sys.path.insert(0, str(module_path.parent))

    spec = importlib.util.spec_from_file_location("optimizer_module", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Find the class that inherits from AbstractOptimizer or looks right
    # Logic: Look for the class used in 'experiment_main(TheClass)' usually at bottom
    # Or just grep for a class ending in Optimizer
    
    # Heuristic: Iterate attributes
    for name, obj in vars(module).items():
        if isinstance(obj, type) and name != "AbstractOptimizer" and "Optimizer" in name:
            return obj
            
    # Fallback: User might have subclassed AbstractOptimizer without naming it *Optimizer
    # We really should mimic how bayesmark loads it, but bayesmark is complex.
    # Let's try to assume there's only one main class defined in the file.
    return None

def main():
    parser = argparse.ArgumentParser(description="Run Optimizer against External Benchmark")
    parser.add_argument("--optimizer", required=True, help="Path to optimizer folder or file")
    parser.add_argument("--benchmark", required=True, help="Name of the benchmark")
    parser.add_argument("--task", default=None, help="Task ID")
    parser.add_argument("--dim", type=int, default=None, help="Dimension (for BBOB)")
    parser.add_argument("--instance", type=int, default=1, help="Instance (for BBOB)")
    parser.add_argument("--dataset", default=None, help="Dataset (for Bayesmark)")
    parser.add_argument("--benchmark-python", default=str(DEFAULT_BENCHMARK_PYTHON), help="Path to python in benchmark env")
    parser.add_argument("--n-iters", type=int, default=16, help="Number of iterations")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    # Set random seed if provided
    if args.seed is not None:
        np.random.seed(args.seed)
        try:
            import random
            random.seed(args.seed)
        except:
            pass

    # Determine which benchmark environment to use
    # BBOB benchmarks require separate environment with COCO library
    if args.benchmark == 'bbob':
        benchmark_python = str(BBOB_BENCHMARK_PYTHON)
    else:
        benchmark_python = args.benchmark_python

    # 1. Start Benchmark Service
    cmd = [
        benchmark_python,
        str(project_root / "benchmarks" / "service.py"),
        "--benchmark", args.benchmark,
        "--instance", str(args.instance)
    ]
    if args.task: cmd.extend(["--task", args.task])
    if args.dim: cmd.extend(["--dim", str(args.dim)])
    if args.dataset: cmd.extend(["--dataset", args.dataset])

    print(f"Starting benchmark service: {' '.join(cmd)}")
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr, # Pipe stderr to console
        universal_newlines=True,
        bufsize=1 # Line buffered
    )

    try:
        # 2. Handshake
        print("Waiting for benchmark handshake...")
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("Benchmark service failed to start (no output)")
        
        handshake = json.loads(line)
        if handshake['status'] != 'ready':
            raise RuntimeError(f"Benchmark service error: {handshake.get('message')}")
        
        api_config = handshake['config']
        print(f"Benchmark ready. Config: {len(api_config)} parameters")

        # 3. Load Optimizer
        print(f"Loading optimizer from {args.optimizer}...")
        OptClass = load_optimizer_class(args.optimizer)
        if not OptClass:
            raise ValueError("Could not find Optimizer class in specified file.")
        
        print(f"Initializing {OptClass.__name__}...")
        opt = OptClass(api_config=api_config)
        
        # 4. Optimization Loop
        scores = []
        
        for i in range(args.n_iters):
            print(f"\nIteration {i+1}/{args.n_iters}")
            
            # Suggest
            suggestions = opt.suggest(args.batch_size)
            print(f"  Suggested {len(suggestions)} points")
            
            # Evaluate (Call Service)
            request = {"action": "evaluate", "params": suggestions}
            process.stdin.write(json.dumps(request, default=json_serializer) + "\n")
            process.stdin.flush()
            
            # Receive Results
            resp_line = process.stdout.readline()
            if not resp_line:
                break
            response = json.loads(resp_line)
            
            if response['status'] != 'ok':
                print(f"  Error in evaluation: {response.get('message')}")
                break
                
            y = response['results']
            min_y = min(y)
            print(f"  Best in batch: {min_y}")
            scores.extend(y)
            
            # Observe
            opt.observe(suggestions, y)

        print("\nOptimization Finished.")
        print(f"Global Best: {min(scores) if scores else 'N/A'}")

    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        if process.poll() is None:
            process.stdin.write(json.dumps({"action": "quit"}) + "\n")
            process.stdin.flush()
            process.terminate()

if __name__ == "__main__":
    main()
