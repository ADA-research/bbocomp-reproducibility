"""
MechBench: Mechanical Engineering Benchmark
Real-world engineering optimization problems

This includes various mechanical design problems such as:
- Welded beam design
- Pressure vessel design
- Spring design
- Gear train design
"""

from typing import List, Tuple, Dict, Any
import numpy as np
from .base import BaseBenchmark


class MechBenchBenchmark(BaseBenchmark):
    """
    Mechanical engineering design benchmark problems.
    
    Available problems:
    - welded_beam: Minimize cost while meeting stress/deflection constraints
    - pressure_vessel: Minimize cost of pressure vessel
    - spring_design: Minimize weight of tension/compression spring
    - gear_train: Design gear train to achieve specific gear ratio
    """
    
    PROBLEMS = {
        'welded_beam': {
            'dimension': 4,
            'bounds': [(0.1, 2.0), (0.1, 10.0), (0.1, 10.0), (0.1, 2.0)],
            'description': 'Welded beam design optimization'
        },
        'pressure_vessel': {
            'dimension': 4,
            'bounds': [(0.0625, 6.1875), (0.0625, 6.1875), (10.0, 200.0), (10.0, 200.0)],
            'description': 'Pressure vessel design optimization'
        },
        'spring_design': {
            'dimension': 3,
            'bounds': [(0.05, 2.0), (0.25, 1.3), (2.0, 15.0)],
            'description': 'Tension/compression spring design'
        },
        'gear_train': {
            'dimension': 4,
            'bounds': [(12, 60), (12, 60), (12, 60), (12, 60)],
            'description': 'Gear train design (discrete)'
        },
    }
    
    def __init__(self,
                 problem: str = 'welded_beam',
                 budget: int = 100,
                 penalty_weight: float = 1e6,
                 **kwargs):
        """
        Initialize MechBench benchmark.
        
        Args:
            problem: Problem name ('welded_beam', 'pressure_vessel', 'spring_design', 'gear_train')
            budget: Number of configurations to evaluate
            penalty_weight: Penalty for constraint violations
            **kwargs: Additional arguments for BaseBenchmark
        """
        if problem not in self.PROBLEMS:
            raise ValueError(f"Unknown problem: {problem}. Available: {list(self.PROBLEMS.keys())}")
        
        self.problem_name = problem
        self.penalty_weight = penalty_weight
        problem_info = self.PROBLEMS[problem]
        
        dimension = problem_info['dimension']
        self.problem_bounds = problem_info['bounds']
        
        name = f"mechbench_{problem}"
        super().__init__(name=name, dimension=dimension, budget=budget, **kwargs)
    
    def evaluate(self, x: List[float]) -> float:
        """Evaluate mechanical design problem."""
        x = np.array(x, dtype=float)
        
        if self.problem_name == 'welded_beam':
            return self._welded_beam(x)
        elif self.problem_name == 'pressure_vessel':
            return self._pressure_vessel(x)
        elif self.problem_name == 'spring_design':
            return self._spring_design(x)
        elif self.problem_name == 'gear_train':
            return self._gear_train(x)
        else:
            return float('inf')
    
    def _welded_beam(self, x: np.ndarray) -> float:
        """
        Welded beam design problem.
        Variables: h (weld thickness), l (length), t (bar thickness), b (bar width)
        Objective: Minimize cost
        Constraints: shear stress, bending stress, buckling, deflection
        """
        h, l, t, b = x
        
        # Objective: Cost
        cost = 1.10471 * h**2 * l + 0.04811 * t * b * (14.0 + l)
        
        # Constraints
        P = 6000  # Load (lb)
        L = 14  # Length (in)
        E = 30e6  # Modulus of elasticity
        G = 12e6  # Shear modulus
        tau_max = 13600  # Max shear stress
        sigma_max = 30000  # Max normal stress
        delta_max = 0.25  # Max deflection
        
        # Shear stress components
        tau_1 = P / (np.sqrt(2) * h * l)
        tau_2 = P * (L + l/2) * np.sqrt((l/2)**2 + ((h+t)/2)**2) / (np.sqrt(2) * h * l * (l**2/12 + ((h+t)/2)**2))
        tau_prime = np.sqrt(tau_1**2 + tau_2**2 + 2 * tau_1 * tau_2 * l / (2 * np.sqrt((l/2)**2 + ((h+t)/2)**2)))
        
        # Normal stress
        sigma = 6 * P * L / (b * t**2)
        
        # Buckling
        P_c = 4.013 * E * np.sqrt(t**2 * b**6 / 36) / L**2 * (1 - t / (2*L) * np.sqrt(E / (4*G)))
        
        # Deflection
        delta = 4 * P * L**3 / (E * b * t**3)
        
        # Penalty for constraint violations
        penalty = 0
        if tau_prime > tau_max:
            penalty += self.penalty_weight * (tau_prime - tau_max)**2
        if sigma > sigma_max:
            penalty += self.penalty_weight * (sigma - sigma_max)**2
        if P > P_c:
            penalty += self.penalty_weight * (P - P_c)**2
        if delta > delta_max:
            penalty += self.penalty_weight * (delta - delta_max)**2
        if h > b:
            penalty += self.penalty_weight * (h - b)**2
        
        return cost + penalty
    
    def _pressure_vessel(self, x: np.ndarray) -> float:
        """
        Pressure vessel design problem.
        Variables: Ts (shell thickness), Th (head thickness), R (radius), L (length)
        Objective: Minimize cost
        """
        Ts, Th, R, L = x
        
        # Objective: Total cost
        cost = 0.6224 * Ts * R * L + 1.7781 * Th * R**2 + 3.1661 * Ts**2 * L + 19.84 * Ts**2 * R
        
        # Constraints
        penalty = 0
        if -Ts + 0.0193 * R > 0:
            penalty += self.penalty_weight * (-Ts + 0.0193 * R)**2
        if -Th + 0.00954 * R > 0:
            penalty += self.penalty_weight * (-Th + 0.00954 * R)**2
        if -np.pi * R**2 * L - 4/3 * np.pi * R**3 + 1296000 > 0:
            penalty += self.penalty_weight * (-np.pi * R**2 * L - 4/3 * np.pi * R**3 + 1296000)**2
        if L - 240 > 0:
            penalty += self.penalty_weight * (L - 240)**2
        
        return cost + penalty
    
    def _spring_design(self, x: np.ndarray) -> float:
        """
        Tension/compression spring design.
        Variables: d (wire diameter), D (mean coil diameter), N (number of coils)
        Objective: Minimize weight
        """
        d, D, N = x
        
        # Objective: Weight
        weight = (N + 2) * D * d**2
        
        # Constraints
        penalty = 0
        
        # Shear stress constraint
        if 1 - D**3 * N / (71785 * d**4) > 0:
            penalty += self.penalty_weight * (1 - D**3 * N / (71785 * d**4))**2
        
        # Surge frequency constraint
        if 4*D - d / (12566 * (D * d**3 - d**4)) + 1 / (5108 * d**2) - 1 > 0:
            penalty += self.penalty_weight * (4*D - d / (12566 * (D * d**3 - d**4)) + 1 / (5108 * d**2) - 1)**2
        
        # Deflection constraint
        if 1 - 140.45 * d / (D**2 * N) > 0:
            penalty += self.penalty_weight * (1 - 140.45 * d / (D**2 * N))**2
        
        # Geometric constraint
        if (D + d) / 1.5 - 1 > 0:
            penalty += self.penalty_weight * ((D + d) / 1.5 - 1)**2
        
        return weight + penalty
    
    def _gear_train(self, x: np.ndarray) -> float:
        """
        Gear train design problem.
        Variables: Number of teeth on 4 gears
        Objective: Achieve gear ratio of 1/6.931
        """
        # Round to integers (discrete problem)
        x = np.round(x).astype(int)
        Ta, Tb, Tc, Td = x
        
        # Gear ratio error
        target_ratio = 1 / 6.931
        actual_ratio = (Tb * Td) / (Ta * Tc)
        error = (actual_ratio - target_ratio)**2
        
        return error
    
    def get_bounds(self) -> Tuple[List[float], List[float]]:
        """Get search space bounds."""
        lower = [b[0] for b in self.problem_bounds]
        upper = [b[1] for b in self.problem_bounds]
        return lower, upper
    
    def get_api_config(self) -> Dict[str, Any]:
        """Get API configuration."""
        api_config = {}
        
        # Determine if problem has integer variables
        is_discrete = self.problem_name == 'gear_train'
        
        for i, (lower, upper) in enumerate(self.problem_bounds):
            api_config[f'x{i}'] = {
                'type': 'int' if is_discrete else 'real',
                'space': 'linear',
                'range': (float(lower), float(upper))
            }
        
        return api_config


def get_mechbench_suite():
    """
    Get all mechanical engineering benchmarks.
    
    Returns:
        List of MechBenchBenchmark instances
    """
    benchmarks = []
    for problem_name in MechBenchBenchmark.PROBLEMS.keys():
        benchmarks.append(MechBenchBenchmark(problem=problem_name))
    
    return benchmarks
