import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable, Any
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
import json
import os
from dataclasses import dataclass, asdict


@dataclass
class ParameterSet:
    entry_z_threshold: float
    exit_z_threshold: float
    hedge_method: str
    window_size: int
    adaptive_window: bool
    min_trade_size: float
    commission_rate: float
    slippage_rate: float
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def __str__(self) -> str:
        """String representation."""
        return f"entry_z={self.entry_z_threshold}, exit_z={self.exit_z_threshold}, method={self.hedge_method}"


@dataclass
class OptimizationResult:
    parameters: ParameterSet
    metrics: Dict[str, float]
    score: float
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "parameters": self.parameters.to_dict(),
            "metrics": self.metrics,
            "score": self.score
        }


class ParameterOptimizer:
    """
    Comprehensive parameter optimization system for statistical arbitrage strategies.
    """
    
    def __init__(self, scoring_metric: str = "sharpe_ratio", 
                 validation_split: float = 0.3,
                 n_jobs: int = 1):
        """
        Initialize parameter optimizer.
        
        Args:
            scoring_metric: Metric to optimize ('sharpe_ratio', 'total_return_pct', 'calmar_ratio')
            validation_split: Fraction of data to use for validation
            n_jobs: Number of parallel jobs for optimization
        """
        self.scoring_metric = scoring_metric
        self.validation_split = validation_split
        self.n_jobs = n_jobs
        
    def define_parameter_grid(self, 
                            entry_z_range: Tuple[float, float, int] = (1.5, 3.0, 4),
                            exit_z_range: Tuple[float, float, int] = (0.2, 1.0, 5),
                            hedge_methods: List[str] = ["ols", "rls", "kalman"],
                            window_sizes: List[int] = [30, 60, 120],
                            adaptive_windows: List[bool] = [False, True],
                            min_trade_sizes: List[float] = [0.01],
                            commission_rates: List[float] = [0.001, 0.002],
                            slippage_rates: List[float] = [0.0005, 0.001]) -> List[ParameterSet]:
        """
        Define parameter grid for optimization.
        
        Args:
            entry_z_range: (min, max, num_points) for entry z-score thresholds
            exit_z_range: (min, max, num_points) for exit z-score thresholds
            hedge_methods: List of hedge ratio methods to test
            window_sizes: List of window sizes for rolling calculations
            adaptive_windows: Whether to use adaptive windows
            min_trade_sizes: Minimum trade sizes
            commission_rates: Commission rates to test
            slippage_rates: Slippage rates to test
            
        Returns:
            List of parameter sets to test
        """
        # Setup entry and exit thresholds
        entry_z_values = np.linspace(entry_z_range[0], entry_z_range[1], entry_z_range[2])
        exit_z_values = np.linspace(exit_z_range[0], exit_z_range[1], exit_z_range[2])
        
        parameter_combinations = product(
            entry_z_values,
            exit_z_values,
            hedge_methods,
            window_sizes,
            adaptive_windows,
            min_trade_sizes,
            commission_rates,
            slippage_rates
        )
        
        parameter_sets = []
        for combo in parameter_combinations:
            # Skip invalid combinations
            entry_z, exit_z = combo[0], combo[1]
            if exit_z >= entry_z:  # Exit threshold must be smaller
                continue
                
            param_set = ParameterSet(
                entry_z_threshold=entry_z,
                exit_z_threshold=exit_z,
                hedge_method=combo[2],
                window_size=combo[3],
                adaptive_window=combo[4],
                min_trade_size=combo[5],
                commission_rate=combo[6],
                slippage_rate=combo[7]
            )
            parameter_sets.append(param_set)
            
        print(f"Generated {len(parameter_sets)} parameter combinations")
        return parameter_sets
    
    def evaluate_parameter_set(self, param_set: ParameterSet, train_data: pd.DataFrame, 
                             test_data: pd.DataFrame) -> OptimizationResult:
        """
        Evaluate a single parameter set.
        
        Args:
            param_set: Parameter set to evaluate
            train_data: Training data
            test_data: Test data (for validation)
            
        Returns:
            Optimization result
        """
        try:
            # Import here to avoid circular imports
            from research.enhanced_signals import compute_enhanced_signals
            from backtester.professional_backtest import (
                ProfessionalBacktester, SlippageModel, CommissionModel, OrderSide
            )
            
            # Compute signals on training data
            df_train = compute_enhanced_signals(
                train_data, 
                method=param_set.hedge_method,
                adaptive_window=param_set.adaptive_window
            )
            
            # Setup backtester
            slippage_model = SlippageModel(base_slippage=param_set.slippage_rate)
            commission_model = CommissionModel(commission_rate=param_set.commission_rate)
            
            backtester = ProfessionalBacktester(
                initial_capital=100000,
                slippage_model=slippage_model,
                commission_model=commission_model,
                min_trade_size=param_set.min_trade_size
            )
            
            # Run backtest
            current_position = 0  # 0: flat, 1: long spread, -1: short spread
            
            for idx, row in df_train.iterrows():
                timestamp = row.get('ts', pd.Timestamp.now())
                x_price = row['x']
                y_price = row['y']
                z_score = row['z']
                
                # Trading logic
                if current_position == 0:  # No position
                    if z_score > param_set.entry_z_threshold:
                        # Short spread: sell Y, buy X
                        backtester.execute_trade(timestamp, "Y", OrderSide.SELL, 1.0, y_price)
                        backtester.execute_trade(timestamp, "X", OrderSide.BUY, row['beta'], x_price)
                        current_position = -1
                    elif z_score < -param_set.entry_z_threshold:
                        # Long spread: buy Y, sell X
                        backtester.execute_trade(timestamp, "Y", OrderSide.BUY, 1.0, y_price)
                        backtester.execute_trade(timestamp, "X", OrderSide.SELL, row['beta'], x_price)
                        current_position = 1
                        
                elif abs(z_score) < param_set.exit_z_threshold:
                    # Close position
                    if current_position == 1:
                        # Close long spread: sell Y, buy X
                        backtester.execute_trade(timestamp, "Y", OrderSide.SELL, 1.0, y_price)
                        backtester.execute_trade(timestamp, "X", OrderSide.BUY, row['beta'], x_price)
                    else:
                        # Close short spread: buy Y, sell X
                        backtester.execute_trade(timestamp, "Y", OrderSide.BUY, 1.0, y_price)
                        backtester.execute_trade(timestamp, "X", OrderSide.SELL, row['beta'], x_price)
                    current_position = 0
                    
                # Mark to market
                backtester.mark_to_market(timestamp, {"X": x_price, "Y": y_price})
            
            # Get performance metrics
            metrics = backtester.get_performance_metrics()
            
            # Calculate score
            if self.scoring_metric in metrics and not isinstance(metrics[self.scoring_metric], str):
                score = float(metrics[self.scoring_metric])
                if self.scoring_metric == "max_drawdown_pct":
                    score = -score  # Convert to positive (lower drawdown is better)
            else:
                score = -999999  # Penalty for invalid results
                
            return OptimizationResult(
                parameters=param_set,
                metrics=metrics,
                score=score
            )
            
        except Exception as e:
            warnings.warn(f"Error evaluating parameters {param_set}: {e}")
            return OptimizationResult(
                parameters=param_set,
                metrics={"error": str(e)},
                score=-999999
            )
    
    def grid_search(self, data: pd.DataFrame, 
                   parameter_sets: Optional[List[ParameterSet]] = None) -> List[OptimizationResult]:
        """
        Perform grid search optimization.
        
        Args:
            data: Full dataset
            parameter_sets: Parameter sets to test (if None, generates default grid)
            
        Returns:
            List of optimization results sorted by score
        """
        if parameter_sets is None:
            parameter_sets = self.define_parameter_grid()
        
        # Split data
        split_idx = int(len(data) * (1 - self.validation_split))
        train_data = data.iloc[:split_idx].reset_index(drop=True)
        test_data = data.iloc[split_idx:].reset_index(drop=True)
        
        print(f"Training on {len(train_data)} samples, validating on {len(test_data)} samples")
        
        results = []
        
        if self.n_jobs == 1:
            # Serial execution
            for i, param_set in enumerate(parameter_sets):
                if i % 10 == 0:
                    print(f"Evaluating parameter set {i+1}/{len(parameter_sets)}")
                result = self.evaluate_parameter_set(param_set, train_data, test_data)
                results.append(result)
        else:
            # Parallel execution
            print(f"Running optimization with {self.n_jobs} parallel jobs...")
            with ProcessPoolExecutor(max_workers=self.n_jobs) as executor:
                future_to_params = {
                    executor.submit(self.evaluate_parameter_set, param_set, train_data, test_data): param_set
                    for param_set in parameter_sets
                }
                
                for future in as_completed(future_to_params):
                    result = future.result()
                    results.append(result)
                    if len(results) % 10 == 0:
                        print(f"Completed {len(results)}/{len(parameter_sets)} parameter sets")
        
        # Sort by score (descending)
        results.sort(key=lambda x: x.score, reverse=True)
        
        return results
    
    def walk_forward_analysis(self, data: pd.DataFrame, 
                            best_params: ParameterSet,
                            window_size: int = 500,
                            step_size: int = 100) -> List[Dict]:
        """
        Perform walk-forward analysis to test parameter stability.
        
        Args:
            data: Full dataset
            best_params: Best parameter set from optimization
            window_size: Size of training window
            step_size: Step size for rolling window
            
        Returns:
            List of results for each time period
        """
        results = []
        
        for start_idx in range(0, len(data) - window_size, step_size):
            end_idx = start_idx + window_size
            
            # Get training and test windows
            train_data = data.iloc[start_idx:end_idx].reset_index(drop=True)
            test_start = end_idx
            test_end = min(end_idx + step_size, len(data))
            test_data = data.iloc[test_start:test_end].reset_index(drop=True)
            
            if len(test_data) < 10:  # Need minimum test data
                continue
                
            # Evaluate on this period
            result = self.evaluate_parameter_set(best_params, train_data, test_data)
            
            period_result = {
                "period_start": start_idx,
                "period_end": end_idx,
                "test_start": test_start,
                "test_end": test_end,
                "metrics": result.metrics,
                "score": result.score
            }
            
            results.append(period_result)
            
        return results


class RobustnessAnalyzer:
    """
    Robustness analysis for statistical arbitrage strategies.
    """
    
    @staticmethod
    def monte_carlo_validation(data: pd.DataFrame, 
                             best_params: ParameterSet,
                             n_simulations: int = 100,
                             noise_level: float = 0.01) -> Dict:
        """
        Monte Carlo validation with noisy data.
        
        Args:
            data: Original dataset
            best_params: Best parameter set
            n_simulations: Number of Monte Carlo simulations
            noise_level: Level of noise to add to prices
            
        Returns:
            Summary of Monte Carlo results
        """
        optimizer = ParameterOptimizer()
        scores = []
        all_metrics = []
        
        for i in range(n_simulations):
            # Add noise to data
            noisy_data = data.copy()
            noise_x = np.random.normal(0, noise_level, len(data)) * data['x']
            noise_y = np.random.normal(0, noise_level, len(data)) * data['y']
            
            noisy_data['x'] = data['x'] + noise_x
            noisy_data['y'] = data['y'] + noise_y
            
            # Split data
            split_idx = int(len(noisy_data) * 0.7)
            train_data = noisy_data.iloc[:split_idx].reset_index(drop=True)
            test_data = noisy_data.iloc[split_idx:].reset_index(drop=True)
            
            # Evaluate
            result = optimizer.evaluate_parameter_set(best_params, train_data, test_data)
            scores.append(result.score)
            all_metrics.append(result.metrics)
            
            if (i + 1) % 10 == 0:
                print(f"Completed {i + 1}/{n_simulations} Monte Carlo simulations")
        
        # Compute statistics
        scores = np.array([s for s in scores if s > -999999])  # Filter out failed runs
        
        if len(scores) == 0:
            return {"error": "All Monte Carlo simulations failed"}
        
        # Aggregate metrics
        metric_summary = {}
        for metric in all_metrics[0].keys():
            if metric != "error":
                values = [m.get(metric, 0) for m in all_metrics if metric in m and not isinstance(m[metric], str)]
                if values:
                    metric_summary[metric] = {
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values)),
                        "min": float(np.min(values)),
                        "max": float(np.max(values)),
                        "q25": float(np.percentile(values, 25)),
                        "q75": float(np.percentile(values, 75))
                    }
        
        return {
            "n_successful_runs": len(scores),
            "n_total_runs": n_simulations,
            "success_rate": len(scores) / n_simulations,
            "score_statistics": {
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "min": float(np.min(scores)),
                "max": float(np.max(scores)),
                "q25": float(np.percentile(scores, 25)),
                "q75": float(np.percentile(scores, 75))
            },
            "metric_summary": metric_summary
        }
    
    @staticmethod
    def parameter_sensitivity_analysis(data: pd.DataFrame,
                                     base_params: ParameterSet,
                                     sensitivity_ranges: Dict[str, List[float]]) -> Dict:
        """
        Analyze sensitivity to individual parameters.
        
        Args:
            data: Dataset to analyze
            base_params: Base parameter set
            sensitivity_ranges: Dict of parameter names to ranges to test
            
        Returns:
            Sensitivity analysis results
        """
        optimizer = ParameterOptimizer()
        sensitivity_results = {}
        
        # Split data
        split_idx = int(len(data) * 0.7)
        train_data = data.iloc[:split_idx].reset_index(drop=True)
        test_data = data.iloc[split_idx:].reset_index(drop=True)
        
        for param_name, param_values in sensitivity_ranges.items():
            print(f"Analyzing sensitivity to {param_name}...")
            param_results = []
            
            for value in param_values:
                # Create modified parameter set
                modified_params = ParameterSet(**base_params.to_dict())
                setattr(modified_params, param_name, value)
                
                # Evaluate
                result = optimizer.evaluate_parameter_set(modified_params, train_data, test_data)
                param_results.append({
                    "parameter_value": value,
                    "score": result.score,
                    "metrics": result.metrics
                })
            
            sensitivity_results[param_name] = param_results
            
        return sensitivity_results


def run_comprehensive_optimization(data: pd.DataFrame, 
                                 output_dir: str = "results/optimization",
                                 n_jobs: int = 1) -> Dict:
    """
    Run comprehensive optimization and robustness analysis.
    
    Args:
        data: Dataset to optimize on
        output_dir: Output directory for results
        n_jobs: Number of parallel jobs
        
    Returns:
        Summary of all optimization results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=== Starting Comprehensive Parameter Optimization ===")
    
    # Setup optimizer
    optimizer = ParameterOptimizer(scoring_metric="sharpe_ratio", n_jobs=n_jobs)
    
    # Define parameter grid (smaller for demo)
    parameter_sets = optimizer.define_parameter_grid(
        entry_z_range=(1.5, 2.5, 3),
        exit_z_range=(0.3, 0.7, 3),
        hedge_methods=["ols", "rls"],
        window_sizes=[60, 120],
        adaptive_windows=[False, True],
        commission_rates=[0.001],
        slippage_rates=[0.0005]
    )
    
    # Grid search
    print("1. Running grid search...")
    grid_results = optimizer.grid_search(data, parameter_sets)
    
    # Save grid search results
    grid_results_json = [result.to_dict() for result in grid_results]
    with open(f"{output_dir}/grid_search_results.json", "w") as f:
        json.dump(grid_results_json, f, indent=2)
    
    # Get best parameters
    best_result = grid_results[0]
    best_params = best_result.parameters
    
    print(f"Best parameters: {best_params}")
    print(f"Best score: {best_result.score:.4f}")
    
    # Walk-forward analysis
    print("2. Running walk-forward analysis...")
    wf_results = optimizer.walk_forward_analysis(data, best_params)
    
    with open(f"{output_dir}/walk_forward_results.json", "w") as f:
        json.dump(wf_results, f, indent=2)
    
    # Monte Carlo validation
    print("3. Running Monte Carlo validation...")
    mc_results = RobustnessAnalyzer.monte_carlo_validation(data, best_params, n_simulations=20)
    
    with open(f"{output_dir}/monte_carlo_results.json", "w") as f:
        json.dump(mc_results, f, indent=2)
    
    # Parameter sensitivity analysis
    print("4. Running parameter sensitivity analysis...")
    sensitivity_ranges = {
        "entry_z_threshold": np.linspace(1.0, 3.0, 5).tolist(),
        "exit_z_threshold": np.linspace(0.1, 1.0, 5).tolist(),
        "window_size": [30, 60, 120, 180, 240]
    }
    
    sensitivity_results = RobustnessAnalyzer.parameter_sensitivity_analysis(
        data, best_params, sensitivity_ranges)
    
    with open(f"{output_dir}/sensitivity_analysis.json", "w") as f:
        json.dump(sensitivity_results, f, indent=2)
    
    # Summary
    summary = {
        "best_parameters": best_params.to_dict(),
        "best_score": best_result.score,
        "best_metrics": best_result.metrics,
        "total_parameter_sets_tested": len(parameter_sets),
        "walk_forward_periods": len(wf_results),
        "monte_carlo_success_rate": mc_results.get("success_rate", 0),
        "optimization_completed": pd.Timestamp.now().isoformat()
    }
    
    with open(f"{output_dir}/optimization_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"Optimization complete! Results saved to {output_dir}/")
    
    return summary


if __name__ == "__main__":
    print("=== Parameter Optimization ===")
    
    from data.synthetic import generate_cointegrated_series
    
    data = generate_cointegrated_series(n=1000)
    
    # Run comprehensive optimization
    summary = run_comprehensive_optimization(data, n_jobs=1)
    
    print("\nOptimization Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")