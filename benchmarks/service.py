import sys
import json
import argparse
import traceback
import numpy as np
from pathlib import Path

# Add project root to sys.path to find benchmarks module
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Suppress stdout during imports to prevent pollution of JSON stream
# Many benchmarks print warnings if dependencies are missing
import contextlib
@contextlib.contextmanager
def suppress_stdout():
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

import os
with suppress_stdout():
    from benchmarks import get_benchmark

def json_serializer(obj):
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Type {type(obj)} not serializable")

def main():
    parser = argparse.ArgumentParser(description="Benchmark Service")
    parser.add_argument("--benchmark", required=True, help="Name of the benchmark")
    parser.add_argument("--task", default=None, help="Task ID/Function for the benchmark")
    parser.add_argument("--dim", type=int, default=None, help="Dimension (for BBOB)")
    parser.add_argument("--instance", type=int, default=1, help="Instance (for BBOB)")
    parser.add_argument("--dataset", default=None, help="Dataset (for Bayesmark)")
    args = parser.parse_args()

    try:
        # Load benchmark
        kwargs = {}
        
        # Map task argument to benchmark-specific parameter names
        if args.task:
            if args.benchmark == 'mechbench':
                kwargs['problem'] = args.task  # MechBench uses 'problem'
            elif args.benchmark == 'bayesmark':
                kwargs['model'] = args.task  # Bayesmark uses 'model'
            else:
                kwargs['task_id'] = args.task  # Default for others
        
        if args.dataset:
            kwargs['dataset'] = args.dataset  # For Bayesmark
        
        if args.dim: 
            kwargs['dim'] = args.dim if args.benchmark != 'bbob' else args.dim
            if args.benchmark == 'bbob':
                kwargs['dimension'] = args.dim  # BBOB uses 'dimension'
        
        if args.instance: 
            kwargs['instance'] = args.instance

        benchmark = get_benchmark(args.benchmark, **kwargs)
        
        # 1. Send Configuration (Handshake)
        config = benchmark.get_api_config()
        # sort keys to ensure deterministic order if needed, but usually insertion order
        # For MechBench x0, x1... it's fine.
        # But to be safe for vector conversion, let's cache the keys
        param_names = list(config.keys())
        
        print(json.dumps({
            "status": "ready",
            "config": config,
            "bounds": benchmark.get_bounds()
        }, default=json_serializer))
        sys.stdout.flush()

        # 2. Event Loop
        for line in sys.stdin:
            try:
                if not line.strip():
                    continue
                
                request = json.loads(line)
                action = request.get("action")

                if action == "evaluate":
                    # request['params'] should be a list of dicts (batch) or single dict
                    candidates = request.get("params")
                    
                    # Ensure it's a list for internal processing
                    if not isinstance(candidates, list):
                        candidates = [candidates]
                    
                    results = []
                    for cand in candidates:
                        # Convert dict to list if necessary
                        if isinstance(cand, dict):
                            # Extract values in the order defined by param_names
                            try:
                                x = [cand[name] for name in param_names]
                            except KeyError as e:
                                raise ValueError(f"Missing parameter in suggestion: {e}")
                        else:
                            x = cand

                        val = benchmark.evaluate(x)
                        results.append(val)
                    
                    print(json.dumps({
                        "status": "ok",
                        "results": results
                    }, default=json_serializer))
                    sys.stdout.flush()

                elif action == "quit":
                    break
            except Exception as e:
                print(json.dumps({
                    "status": "error",
                    "message": str(e),
                    "traceback": traceback.format_exc()
                }))
                sys.stdout.flush()

    except Exception as e:
        print(json.dumps({
            "status": "fatal",
            "message": str(e),
            "traceback": traceback.format_exc()
        }))
        sys.stdout.flush()

if __name__ == "__main__":
    main()
