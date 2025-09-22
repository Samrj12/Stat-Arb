# Research module for signal generation and optimization
from .enhanced_signals import compute_enhanced_signals, RLSHedge, KalmanHedgeFilter
from .optimization import run_comprehensive_optimization, ParameterOptimizer

__all__ = ['compute_enhanced_signals', 'RLSHedge', 'KalmanHedgeFilter', 
           'run_comprehensive_optimization', 'ParameterOptimizer']