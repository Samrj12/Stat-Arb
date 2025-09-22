"""
Comprehensive visualization suite for Statistical Arbitrage backtesting.
Includes PnL curves, performance dashboards, parameter heatmaps, and animated plots.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from matplotlib.dates import DateFormatter
from matplotlib.animation import FuncAnimation
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo
from typing import Dict, List, Optional, Tuple, Any
import warnings
import os
import json
from datetime import datetime


class StatArbVisualizer:
    
    def __init__(self, output_dir: str = "results/plots", 
                 style: str = "seaborn-v0_8", 
                 figsize: Tuple[int, int] = (12, 8),
                 dpi: int = 300):
        self.output_dir = output_dir
        self.figsize = figsize
        self.dpi = dpi
        
        # Setup output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
            
        # Color palette
        self.colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e', 
            'success': '#2ca02c',
            'danger': '#d62728',
            'warning': '#ff7f0e',
            'info': '#17a2b8',
            'dark': '#343a40',
            'light': '#f8f9fa'
        }
        
        # Set default parameters
        plt.rcParams.update({
            'figure.figsize': figsize,
            'figure.dpi': dpi,
            'axes.grid': True,
            'grid.alpha': 0.3,
            'axes.facecolor': '#fafafa',
            'figure.facecolor': 'white'
        })
    
    def plot_price_series(self, data: pd.DataFrame, 
                         title: str = "Price Series Comparison",
                         save: bool = True) -> plt.Figure:
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot price series
        ax.plot(data['ts'], data['x'], label='Asset X', 
               color=self.colors['primary'], linewidth=1.5)
        ax.plot(data['ts'], data['y'], label='Asset Y', 
               color=self.colors['secondary'], linewidth=1.5)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Price', fontsize=12)
        ax.legend(loc='upper left')
        
        # Format x-axis if datetime
        if pd.api.types.is_datetime64_any_dtype(data['ts']):
            fig.autofmt_xdate()
            
        plt.tight_layout()
        
        if save:
            plt.savefig(f"{self.output_dir}/price_series.png", dpi=self.dpi, bbox_inches='tight')
            
        return fig
    
    def plot_spread_analysis(self, data: pd.DataFrame, 
                           title: str = "Spread Analysis",
                           save: bool = True) -> plt.Figure:
        fig, axes = plt.subplots(3, 1, figsize=(self.figsize[0], self.figsize[1] * 1.2))
        
        # Spread plot
        axes[0].plot(data['ts'], data['spread'], color=self.colors['dark'], linewidth=1)
        axes[0].set_title('Spread (Y - β*X)', fontweight='bold')
        axes[0].set_ylabel('Spread')
        
        # Z-score plot with entry/exit levels
        axes[1].plot(data['ts'], data['z'], color=self.colors['primary'], linewidth=1)
        axes[1].axhline(y=2.0, color=self.colors['danger'], linestyle='--', alpha=0.7, label='Entry (+2σ)')
        axes[1].axhline(y=-2.0, color=self.colors['danger'], linestyle='--', alpha=0.7, label='Entry (-2σ)')
        axes[1].axhline(y=0.5, color=self.colors['success'], linestyle='--', alpha=0.7, label='Exit (+0.5σ)')
        axes[1].axhline(y=-0.5, color=self.colors['success'], linestyle='--', alpha=0.7, label='Exit (-0.5σ)')
        axes[1].axhline(y=0, color=self.colors['dark'], linestyle='-', alpha=0.3)
        axes[1].set_title('Z-Score with Entry/Exit Levels', fontweight='bold')
        axes[1].set_ylabel('Z-Score')
        axes[1].legend(loc='upper right', fontsize=10)
        
        # Hedge ratio evolution (if available)
        if 'beta' in data.columns:
            axes[2].plot(data['ts'], data['beta'], color=self.colors['warning'], linewidth=1)
            axes[2].set_title('Hedge Ratio (β) Evolution', fontweight='bold')
            axes[2].set_ylabel('Beta')
        else:
            axes[2].remove()
            
        axes[-1].set_xlabel('Time')
        
        # Format x-axis
        if pd.api.types.is_datetime64_any_dtype(data['ts']):
            for ax in axes:
                ax.tick_params(axis='x', rotation=45)
                
        plt.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        if save:
            plt.savefig(f"{self.output_dir}/spread_analysis.png", dpi=self.dpi, bbox_inches='tight')
            
        return fig
    
    def plot_pnl_curve(self, pnl_history: List[Dict], 
                      title: str = "Portfolio Performance",
                      save: bool = True) -> plt.Figure:
        # Convert to DataFrame
        pnl_df = pd.DataFrame(pnl_history)
        pnl_df['timestamp'] = pd.to_datetime(pnl_df['timestamp'])
        
        fig, axes = plt.subplots(2, 1, figsize=(self.figsize[0], self.figsize[1] * 1.2))
        
        # Equity curve
        axes[0].plot(pnl_df['timestamp'], pnl_df['total_equity'], 
                    color=self.colors['primary'], linewidth=2, label='Total Equity')
        axes[0].axhline(y=pnl_df['total_equity'].iloc[0], 
                       color=self.colors['dark'], linestyle='--', alpha=0.7, label='Initial Capital')
        
        axes[0].set_title('Equity Curve', fontweight='bold')
        axes[0].set_ylabel('Portfolio Value ($)')
        axes[0].legend()
        
        # Calculate and plot drawdown
        running_max = pnl_df['total_equity'].expanding().max()
        drawdown = (pnl_df['total_equity'] - running_max) / running_max * 100
        
        axes[1].fill_between(pnl_df['timestamp'], drawdown, 0, 
                            color=self.colors['danger'], alpha=0.3)
        axes[1].plot(pnl_df['timestamp'], drawdown, 
                    color=self.colors['danger'], linewidth=1)
        axes[1].set_title('Drawdown', fontweight='bold')
        axes[1].set_ylabel('Drawdown (%)')
        axes[1].set_xlabel('Time')
        
        # Format x-axis
        fig.autofmt_xdate()
        
        plt.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        if save:
            plt.savefig(f"{self.output_dir}/pnl_curve.png", dpi=self.dpi, bbox_inches='tight')
            
        return fig
    
    def plot_performance_dashboard(self, metrics: Dict, 
                                 trade_summary: Dict,
                                 save: bool = True) -> plt.Figure:
        fig = plt.figure(figsize=(16, 12))
        
        # Setup grid layout
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Key metrics (top row)
        ax1 = fig.add_subplot(gs[0, :2])
        self._plot_key_metrics(ax1, metrics)
        
        # Risk metrics
        ax2 = fig.add_subplot(gs[0, 2:])
        self._plot_risk_metrics(ax2, metrics)
        
        # Trade statistics
        ax3 = fig.add_subplot(gs[1, :2])
        self._plot_trade_statistics(ax3, trade_summary)
        
        # Returns distribution (placeholder for now)
        ax4 = fig.add_subplot(gs[1, 2:])
        self._plot_returns_distribution(ax4, metrics)
        
        # Rolling performance metrics
        ax5 = fig.add_subplot(gs[2, :])
        ax5.text(0.5, 0.5, 'Rolling Performance Analysis\n(Requires time-series data)', 
                ha='center', va='center', fontsize=12, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor=self.colors['light']))
        ax5.set_xlim(0, 1)
        ax5.set_ylim(0, 1)
        ax5.axis('off')
        
        plt.suptitle('Statistical Arbitrage Performance Dashboard', 
                    fontsize=20, fontweight='bold', y=0.98)
        
        if save:
            plt.savefig(f"{self.output_dir}/performance_dashboard.png", 
                       dpi=self.dpi, bbox_inches='tight')
            
        return fig
    
    def _plot_key_metrics(self, ax, metrics: Dict):
        key_metrics = [
            ('Total Return', f"{metrics.get('total_return_pct', 0):.1f}%"),
            ('Annualized Return', f"{metrics.get('annualized_return_pct', 0):.1f}%"),
            ('Sharpe Ratio', f"{metrics.get('sharpe_ratio', 0):.2f}"),
            ('Max Drawdown', f"{metrics.get('max_drawdown_pct', 0):.1f}%")
        ]
        
        colors = [self.colors['success'] if 'Return' in metric[0] else 
                 self.colors['primary'] if 'Sharpe' in metric[0] else 
                 self.colors['danger'] for metric in key_metrics]
        
        y_pos = np.arange(len(key_metrics))
        values = [float(metric[1].replace('%', '')) for metric in key_metrics]
        
        bars = ax.barh(y_pos, values, color=colors, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([metric[0] for metric in key_metrics])
        ax.set_title('Key Performance Metrics', fontweight='bold')
        
        # Add value labels on bars
        for i, (bar, metric) in enumerate(zip(bars, key_metrics)):
            ax.text(bar.get_width() + max(values) * 0.01, bar.get_y() + bar.get_height()/2,
                   metric[1], va='center', fontweight='bold')
    
    def _plot_risk_metrics(self, ax, metrics: Dict):
        risk_data = [
            ('Volatility', metrics.get('annualized_volatility_pct', 0)),
            ('Max DD', abs(metrics.get('max_drawdown_pct', 0))),
            ('Calmar Ratio', metrics.get('calmar_ratio', 0)),
            ('Win Rate', metrics.get('win_rate_pct', 0))
        ]
        
        labels = [item[0] for item in risk_data]
        sizes = [abs(item[1]) for item in risk_data]
        
        # Risk breakdown pie chart
        wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f',
                                         colors=[self.colors['warning'], self.colors['danger'], 
                                               self.colors['info'], self.colors['success']],
                                         startangle=90)
        
        ax.set_title('Risk Metrics Distribution', fontweight='bold')
    
    def _plot_trade_statistics(self, ax, trade_summary: Dict):
        if trade_summary.get('total_trades', 0) == 0:
            ax.text(0.5, 0.5, 'No trades executed', ha='center', va='center')
            ax.set_title('Trade Statistics', fontweight='bold')
            return
            
        stats = [
            ('Total Trades', trade_summary.get('total_trades', 0)),
            ('Avg Trade Size', f"${trade_summary.get('avg_trade_size', 0):.0f}"),
            ('Total Commission', f"${trade_summary.get('total_commission', 0):.2f}"),
            ('Total Slippage', f"${trade_summary.get('total_slippage', 0):.2f}")
        ]
        
        for i, (label, value) in enumerate(stats):
            ax.text(0.1, 0.8 - i * 0.2, f"{label}: {value}", 
                   fontsize=12, fontweight='bold', 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor=self.colors['light']))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.set_title('Trade Statistics', fontweight='bold')
    
    def _plot_returns_distribution(self, ax, metrics: Dict):
        # Simulate daily returns for visualization
        np.random.seed(42)
        n_days = metrics.get('total_periods', 100)
        annual_ret = metrics.get('annualized_return_pct', 5) / 100
        volatility = metrics.get('annualized_volatility_pct', 15) / 100
        
        daily_ret = annual_ret / 252
        daily_vol = volatility / np.sqrt(252)
        
        returns = np.random.normal(daily_ret, daily_vol, n_days)
        
        ax.hist(returns * 100, bins=20, alpha=0.7, color=self.colors['primary'], edgecolor='black')
        ax.axvline(x=np.mean(returns) * 100, color=self.colors['danger'], 
                  linestyle='--', label=f'Mean: {np.mean(returns)*100:.2f}%')
        ax.set_xlabel('Daily Returns (%)')
        ax.set_ylabel('Frequency')
        ax.set_title('Returns Distribution', fontweight='bold')
        ax.legend()
    
    def plot_parameter_heatmap(self, optimization_results: List[Dict],
                             param_x: str = "entry_z_threshold",
                             param_y: str = "exit_z_threshold", 
                             metric: str = "sharpe_ratio",
                             save: bool = True) -> plt.Figure:
        # Convert results to DataFrame
        results_data = []
        for result in optimization_results:
            if 'parameters' in result and 'metrics' in result:
                row = result['parameters'].copy()
                row.update(result['metrics'])
                row['score'] = result.get('score', 0)
                results_data.append(row)
        
        if not results_data:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, 'No optimization results available', 
                   ha='center', va='center', fontsize=14)
            return fig
            
        df = pd.DataFrame(results_data)
        
        # Prepare pivot table for heatmap
        if param_x in df.columns and param_y in df.columns and metric in df.columns:
            pivot_table = df.pivot_table(values=metric, index=param_y, columns=param_x, aggfunc='mean')
            
            fig, ax = plt.subplots(figsize=self.figsize)
            
            # Plot heatmap
            im = ax.imshow(pivot_table.values, cmap='RdYlGn', aspect='auto')
            
            # Set ticks and labels
            ax.set_xticks(range(len(pivot_table.columns)))
            ax.set_yticks(range(len(pivot_table.index)))
            ax.set_xticklabels([f"{x:.2f}" for x in pivot_table.columns])
            ax.set_yticklabels([f"{y:.2f}" for y in pivot_table.index])
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label(metric.replace('_', ' ').title())
            
            # Add text annotations
            for i in range(len(pivot_table.index)):
                for j in range(len(pivot_table.columns)):
                    value = pivot_table.values[i, j]
                    if not np.isnan(value):
                        text = ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                                     color='white' if abs(value) > pivot_table.values.std() else 'black')
            
            ax.set_xlabel(param_x.replace('_', ' ').title())
            ax.set_ylabel(param_y.replace('_', ' ').title())
            ax.set_title(f'Parameter Optimization Heatmap: {metric.replace("_", " ").title()}', 
                        fontweight='bold')
            
        else:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, f'Parameters {param_x}, {param_y} or metric {metric} not found', 
                   ha='center', va='center', fontsize=14)
            
        plt.tight_layout()
        
        if save:
            plt.savefig(f"{self.output_dir}/parameter_heatmap.png", dpi=self.dpi, bbox_inches='tight')
            
        return fig
    
    def create_interactive_dashboard(self, data: pd.DataFrame, 
                                   pnl_history: List[Dict],
                                   metrics: Dict,
                                   save: bool = True) -> str:
        # Setup subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=['Price Series', 'Spread & Z-Score', 
                          'Portfolio Value', 'Drawdown',
                          'Trade Distribution', 'Performance Metrics'],
            specs=[[{"secondary_y": True}, {"secondary_y": True}],
                   [{"colspan": 2}, None],
                   [{"type": "bar"}, {"type": "table"}]]
        )
        
        # Price series
        fig.add_trace(
            go.Scatter(x=data['ts'], y=data['x'], name='Asset X', line=dict(color='blue')),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=data['ts'], y=data['y'], name='Asset Y', line=dict(color='orange')),
            row=1, col=1, secondary_y=True
        )
        
        # Spread and Z-score
        fig.add_trace(
            go.Scatter(x=data['ts'], y=data['spread'], name='Spread', line=dict(color='green')),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=data['ts'], y=data['z'], name='Z-Score', line=dict(color='red')),
            row=1, col=2, secondary_y=True
        )
        
        # Add entry/exit lines for z-score
        fig.add_hline(y=2.0, line_dash="dash", line_color="red", row=1, col=2, secondary_y=True)
        fig.add_hline(y=-2.0, line_dash="dash", line_color="red", row=1, col=2, secondary_y=True)
        
        # Portfolio value
        pnl_df = pd.DataFrame(pnl_history)
        pnl_df['timestamp'] = pd.to_datetime(pnl_df['timestamp'])
        
        fig.add_trace(
            go.Scatter(x=pnl_df['timestamp'], y=pnl_df['total_equity'], 
                      name='Portfolio Value', line=dict(color='purple', width=3)),
            row=2, col=1
        )
        
        # Performance metrics table
        metrics_table = [
            ['Metric', 'Value'],
            ['Total Return (%)', f"{metrics.get('total_return_pct', 0):.2f}"],
            ['Sharpe Ratio', f"{metrics.get('sharpe_ratio', 0):.3f}"],
            ['Max Drawdown (%)', f"{metrics.get('max_drawdown_pct', 0):.2f}"],
            ['Win Rate (%)', f"{metrics.get('win_rate_pct', 0):.1f}"]
        ]
        
        fig.add_trace(
            go.Table(
                header=dict(values=metrics_table[0], fill_color='lightblue'),
                cells=dict(values=list(zip(*metrics_table[1:])), fill_color='lavender')
            ),
            row=3, col=2
        )
        
        # Update layout
        fig.update_layout(
            title="Statistical Arbitrage Interactive Dashboard",
            height=1000,
            showlegend=True
        )
        
        # Save to HTML
        if save:
            html_file = f"{self.output_dir}/interactive_dashboard.html"
            pyo.plot(fig, filename=html_file, auto_open=False)
            return html_file
            
        return fig.to_html()
    
    def create_animated_strategy_plot(self, data: pd.DataFrame, 
                                    trades: List[Dict],
                                    save: bool = True) -> str:
        if save:
            # For now, create a static plot showing trade points
            # Full animation would require more complex implementation
            fig, axes = plt.subplots(2, 1, figsize=(14, 10))
            
            # Plot price series with trade markers
            axes[0].plot(data['ts'], data['x'], label='Asset X', alpha=0.7)
            axes[0].plot(data['ts'], data['y'], label='Asset Y', alpha=0.7)
            
            # Mark trade points
            if trades:
                trade_df = pd.DataFrame(trades)
                trade_df['timestamp'] = pd.to_datetime(trade_df['timestamp'])
                
                # Separate buy and sell trades
                buys = trade_df[trade_df['side'] == 'BUY']
                sells = trade_df[trade_df['side'] == 'SELL']
                
                axes[0].scatter(buys['timestamp'], buys['price'], 
                              color='green', marker='^', s=50, label='Buy', alpha=0.8)
                axes[0].scatter(sells['timestamp'], sells['price'], 
                              color='red', marker='v', s=50, label='Sell', alpha=0.8)
            
            axes[0].set_title('Price Series with Trade Execution Points')
            axes[0].legend()
            
            # Plot z-score with entry/exit levels
            axes[1].plot(data['ts'], data['z'], color='blue', linewidth=1)
            axes[1].axhline(y=2.0, color='red', linestyle='--', alpha=0.7, label='Entry (+2σ)')
            axes[1].axhline(y=-2.0, color='red', linestyle='--', alpha=0.7, label='Entry (-2σ)')
            axes[1].axhline(y=0.5, color='green', linestyle='--', alpha=0.7, label='Exit (+0.5σ)')
            axes[1].axhline(y=-0.5, color='green', linestyle='--', alpha=0.7, label='Exit (-0.5σ)')
            axes[1].set_title('Z-Score Evolution with Entry/Exit Signals')
            axes[1].legend()
            
            plt.tight_layout()
            
            filename = f"{self.output_dir}/strategy_execution_timeline.png"
            plt.savefig(filename, dpi=self.dpi, bbox_inches='tight')
            plt.close()
            
            return filename
            
        return "Animation not implemented for non-save mode"
    
    def generate_tearsheet(self, data: pd.DataFrame, 
                          pnl_history: List[Dict],
                          metrics: Dict,
                          trade_summary: Dict,
                          save: bool = True) -> List[str]:
        saved_files = []
        
        print("generating tearsheet...")
        
        # 1. Price series plot
        print("  price series")
        fig1 = self.plot_price_series(data, save=save)
        if save:
            saved_files.append(f"{self.output_dir}/price_series.png")
        plt.close(fig1)
        
        # 2. Spread analysis
        print("  spread analysis")
        fig2 = self.plot_spread_analysis(data, save=save)
        if save:
            saved_files.append(f"{self.output_dir}/spread_analysis.png")
        plt.close(fig2)
        
        # 3. PnL curve
        print("  pnl curve")
        fig3 = self.plot_pnl_curve(pnl_history, save=save)
        if save:
            saved_files.append(f"{self.output_dir}/pnl_curve.png")
        plt.close(fig3)
        
        # 4. Performance dashboard
        print("  dashboard")
        fig4 = self.plot_performance_dashboard(metrics, trade_summary, save=save)
        if save:
            saved_files.append(f"{self.output_dir}/performance_dashboard.png")
        plt.close(fig4)
        
        # 5. Interactive dashboard
        print("  interactive plot")
        if save:
            html_file = self.create_interactive_dashboard(data, pnl_history, metrics, save=save)
            saved_files.append(html_file)
        
        print(f"debug: files saved: {len(saved_files)}")
        
        return saved_files


# Convenience function
def create_visualization_suite(data: pd.DataFrame,
                             pnl_history: List[Dict],
                             metrics: Dict,
                             trade_summary: Dict,
                             optimization_results: Optional[List[Dict]] = None,
                             output_dir: str = "results/plots") -> List[str]:
    visualizer = StatArbVisualizer(output_dir=output_dir)
    
    # Generate tearsheet
    saved_files = visualizer.generate_tearsheet(data, pnl_history, metrics, trade_summary)
    
    # Add parameter heatmap if optimization results available
    if optimization_results:
        print("  param heatmap")
        fig = visualizer.plot_parameter_heatmap(optimization_results)
        saved_files.append(f"{output_dir}/parameter_heatmap.png")
        plt.close(fig)
    
    return saved_files


if __name__ == "__main__":
    print("=== Visualization Suite ===")
    
    from data.synthetic import generate_cointegrated_series
    from research.enhanced_signals import compute_enhanced_signals
    
    data = generate_cointegrated_series(n=500)
    data = compute_enhanced_signals(data, method="rls")
    
    pnl_history = []
    initial_capital = 100000
    for i in range(len(data)):
        pnl = np.random.normal(0, 100) * i * 0.1
        pnl_history.append({
            "timestamp": data['ts'].iloc[i].isoformat(),
            "total_equity": initial_capital + pnl,
            "total_pnl": pnl,
            "cash": initial_capital * 0.5
        })
    
    metrics = {
        "total_return_pct": 15.5,
        "sharpe_ratio": 1.23,
        "max_drawdown_pct": -8.2,
        "win_rate_pct": 65.0,
        "annualized_return_pct": 18.3,
        "annualized_volatility_pct": 14.8,
        "calmar_ratio": 2.23
    }
    
    trade_summary = {
        "total_trades": 45,
        "avg_trade_size": 5000,
        "total_commission": 225.50,
        "total_slippage": 125.25
    }
    
    saved_files = create_visualization_suite(data, pnl_history, metrics, trade_summary)
    
    print(f"debug: generated {len(saved_files)} files:")
    for file in saved_files:
        print(f"  {file}")