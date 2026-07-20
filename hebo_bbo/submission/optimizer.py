# Copyright (C) 2020. Huawei Technologies Co., Ltd. All rights reserved.

# This program is free software; you can redistribute it and/or modify it under
# the terms of the MIT license.

# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE. See the MIT License for more details.

"""
Bayesmark-compatible wrapper for HEBO optimizer.
"""

import numpy as np
import pandas as pd
import torch
from bayesmark.abstract_optimizer import AbstractOptimizer
from bayesmark.experiment import experiment_main

from hebo.design_space.design_space import DesignSpace
from hebo.optimizers.hebo import HEBO

torch.set_num_threads(min(1, torch.get_num_threads()))


class HEBOOptimizer(AbstractOptimizer):
    """HEBO optimizer wrapper for BBO Challenge."""
    
    primary_import = "hebo"
    
    def __init__(self, api_config, **kwargs):
        """Build wrapper class to use HEBO in benchmark.
        
        Parameters
        ----------
        api_config : dict-like of dict-like
            Configuration of the optimization variables. See API description.
        """
        AbstractOptimizer.__init__(self, api_config)
        self.api_config = api_config
        self.space = self.parse_space(api_config)
        self.opt = HEBO(self.space, model_name='gp', rand_sample=None)
        
    def parse_space(self, api_config):
        """Parse API config to HEBO design space."""
        space_list = []
        for param_name in api_config:
            param_config = api_config[param_name]
            
            if param_config['type'] == 'real':
                # Continuous parameter
                space_list.append({
                    'name': param_name,
                    'type': 'num',
                    'lb': param_config['range'][0],
                    'ub': param_config['range'][1]
                })
            elif param_config['type'] == 'int':
                # Integer parameter
                space_list.append({
                    'name': param_name,
                    'type': 'int',
                    'lb': param_config['range'][0],
                    'ub': param_config['range'][1]
                })
            elif param_config['type'] == 'cat':
                # Categorical parameter
                space_list.append({
                    'name': param_name,
                    'type': 'cat',
                    'categories': param_config.get('values', param_config.get('categories', []))
                })
            elif param_config['type'] == 'bool':
                # Boolean parameter
                space_list.append({
                    'name': param_name,
                    'type': 'bool'
                })
            else:
                raise ValueError(f"Unknown parameter type: {param_config['type']}")
        
        return DesignSpace().parse(space_list)
    
    def suggest(self, n_suggestions=1):
        """Get suggestions from the optimizer.
        
        Parameters
        ----------
        n_suggestions : int
            Number of suggestions to return.
            
        Returns
        -------
        next_guess : list of dict
            List of suggestions to evaluate. Each suggestion is a dictionary
            mapping parameter names to suggested values.
        """
        # Get suggestions from HEBO
        rec = self.opt.suggest(n_suggestions=n_suggestions)
        
        # Convert to list of dicts
        suggestions = []
        for i in range(len(rec)):
            suggestion = {}
            for param_name in self.api_config:
                value = rec[param_name].iloc[i]
                
                # Cast to appropriate type
                param_config = self.api_config[param_name]
                if param_config['type'] == 'int':
                    value = int(value)
                elif param_config['type'] == 'bool':
                    value = bool(value)
                elif param_config['type'] == 'real':
                    value = float(value)
                # cat stays as is
                
                suggestion[param_name] = value
            suggestions.append(suggestion)
        
        return suggestions
    
    def observe(self, X, y):
        """Feed observation back to the optimizer.
        
        Parameters
        ----------
        X : list of dict
            Places where the objective function was evaluated.
        y : array-like, shape (n,)
            Corresponding values where objective function was evaluated.
        """
        # Convert X to DataFrame
        df_x = pd.DataFrame(X)
        
        # Ensure columns are in the right order
        df_x = df_x[list(self.api_config.keys())]
        
        # Convert y to numpy array with shape (n, 1)
        arr_y = np.array(y).reshape(-1, 1)
        
        # Feed to HEBO
        self.opt.observe(df_x, arr_y)


if __name__ == "__main__":
    experiment_main(HEBOOptimizer)
