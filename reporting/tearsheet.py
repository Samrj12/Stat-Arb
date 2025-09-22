"""
Professional reporting system for Statistical Arbitrage backtesting.
Generates comprehensive reports, tearsheets, and performance summaries.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
import json
import os
from datetime import datetime
from dataclasses import dataclass, asdict
import warnings
from jinja2 import Template
import base64
from io import BytesIO
import matplotlib.pyplot as plt


@dataclass
class ReportConfig:
    title: str = "Statistical Arbitrage Backtest Report"
    subtitle: str = "Professional Quantitative Analysis"
    author: str = "Quant Research Team"
    include_methodology: bool = True
    include_appendix: bool = True
    output_format: str = "html"  # html, pdf, markdown
    
    def to_dict(self) -> Dict:
        return asdict(self)


class PerformanceReportGenerator:
    
    def __init__(self, config: Optional[ReportConfig] = None):
        self.config = config or ReportConfig()
        
        # HTML template for the report
        self.html_template = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>{{ title }}</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f8f9fa;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            border-radius: 10px;
            margin-bottom: 30px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .header h1 {
            margin: 0;
            font-size: 2.5em;
            font-weight: 300;
        }
        .header p {
            margin: 10px 0 0 0;
            opacity: 0.9;
        }
        .section {
            background: white;
            margin-bottom: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        .section-header {
            background: #f8f9fa;
            padding: 20px;
            border-bottom: 1px solid #dee2e6;
        }
        .section-header h2 {
            margin: 0;
            color: #495057;
            font-size: 1.5em;
        }
        .section-content {
            padding: 30px;
        }
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }
        .metric-card {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            border-left: 4px solid #007bff;
        }
        .metric-value {
            font-size: 2em;
            font-weight: bold;
            color: #007bff;
            margin-bottom: 5px;
        }
        .metric-label {
            color: #6c757d;
            text-transform: uppercase;
            font-size: 0.9em;
            letter-spacing: 1px;
        }
        .positive { color: #28a745; border-left-color: #28a745; }
        .negative { color: #dc3545; border-left-color: #dc3545; }
        .neutral { color: #ffc107; border-left-color: #ffc107; }
        
        .chart-container {
            text-align: center;
            margin: 20px 0;
        }
        .chart-container img {
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        
        .two-column {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
        }
        
        .summary-table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        .summary-table th,
        .summary-table td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #dee2e6;
        }
        .summary-table th {
            background-color: #f8f9fa;
            font-weight: 600;
            color: #495057;
        }
        .summary-table tr:hover {
            background-color: #f8f9fa;
        }
        
        .methodology {
            background: #e3f2fd;
            padding: 20px;
            border-radius: 8px;
            margin: 20px 0;
        }
        
        .footer {
            text-align: center;
            color: #6c757d;
            margin-top: 40px;
            padding: 20px;
            border-top: 1px solid #dee2e6;
        }
        
        .risk-warning {
            background: #fff3cd;
            border: 1px solid #ffeaa7;
            color: #856404;
            padding: 15px;
            border-radius: 8px;
            margin: 20px 0;
        }
        
        @media print {
            body { background: white; }
            .section { page-break-inside: avoid; }
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>{{ title }}</h1>
        <p>{{ subtitle }}</p>
        <p>Generated on {{ generation_date }} | {{ author }}</p>
    </div>
    
    {{ content }}
    
    <div class="footer">
        <p>This report is generated automatically and is for research purposes only.</p>
        <p><strong>Risk Warning:</strong> Past performance is not indicative of future results. 
           All investments carry risk of loss.</p>
    </div>
</body>
</html>
        """
    
    def generate_executive_summary(self, metrics: Dict, trade_summary: Dict) -> str:
        total_return = metrics.get('total_return_pct', 0)
        sharpe = metrics.get('sharpe_ratio', 0)
        max_dd = metrics.get('max_drawdown_pct', 0)
        
        # Determine performance quality
        if sharpe > 1.5 and total_return > 10:
            performance_assessment = "Excellent"
            assessment_class = "positive"
        elif sharpe > 1.0 and total_return > 5:
            performance_assessment = "Good"
            assessment_class = "neutral"
        else:
            performance_assessment = "Needs Improvement"
            assessment_class = "negative"
        
        summary = f"""
        <div class="section">
            <div class="section-header">
                <h2>Executive Summary</h2>
            </div>
            <div class="section-content">
                <div class="metrics-grid">
                    <div class="metric-card {'positive' if total_return > 0 else 'negative'}">
                        <div class="metric-value">{total_return:.1f}%</div>
                        <div class="metric-label">Total Return</div>
                    </div>
                    <div class="metric-card {'positive' if sharpe > 1 else 'neutral' if sharpe > 0.5 else 'negative'}">
                        <div class="metric-value">{sharpe:.2f}</div>
                        <div class="metric-label">Sharpe Ratio</div>
                    </div>
                    <div class="metric-card {'positive' if abs(max_dd) < 10 else 'negative'}">
                        <div class="metric-value">{max_dd:.1f}%</div>
                        <div class="metric-label">Max Drawdown</div>
                    </div>
                    <div class="metric-card {assessment_class}">
                        <div class="metric-value">{performance_assessment}</div>
                        <div class="metric-label">Overall Assessment</div>
                    </div>
                </div>
                
                <p><strong>Strategy Overview:</strong> This report analyzes the performance of a statistical 
                arbitrage strategy over the backtest period. The strategy achieved a total return of 
                {total_return:.1f}% with a Sharpe ratio of {sharpe:.2f}.</p>
                
                <p><strong>Key Highlights:</strong></p>
                <ul>
                    <li>Executed {trade_summary.get('total_trades', 0)} trades during the backtest period</li>
                    <li>Average trade size: ${trade_summary.get('avg_trade_size', 0):,.0f}</li>
                    <li>Total transaction costs: ${trade_summary.get('total_commission', 0) + trade_summary.get('total_slippage', 0):.2f}</li>
                    <li>Maximum drawdown experienced: {abs(max_dd):.1f}%</li>
                </ul>
            </div>
        </div>
        """
        return summary
    
    def generate_performance_metrics(self, metrics: Dict) -> str:
        content = """
        <div class="section">
            <div class="section-header">
                <h2>Performance Metrics</h2>
            </div>
            <div class="section-content">
                <div class="two-column">
                    <div>
                        <h3>Return Metrics</h3>
                        <table class="summary-table">
                            <tr><th>Metric</th><th>Value</th></tr>
        """
        
        return_metrics = [
            ("Total Return", f"{metrics.get('total_return_pct', 0):.2f}%"),
            ("Annualized Return", f"{metrics.get('annualized_return_pct', 0):.2f}%"),
            ("Best Period Return", "N/A"),  # Would need period-by-period data
            ("Worst Period Return", "N/A")
        ]
        
        for metric, value in return_metrics:
            content += f"<tr><td>{metric}</td><td>{value}</td></tr>"
        
        content += """
                        </table>
                    </div>
                    <div>
                        <h3>Risk Metrics</h3>
                        <table class="summary-table">
                            <tr><th>Metric</th><th>Value</th></tr>
        """
        
        risk_metrics = [
            ("Annualized Volatility", f"{metrics.get('annualized_volatility_pct', 0):.2f}%"),
            ("Maximum Drawdown", f"{metrics.get('max_drawdown_pct', 0):.2f}%"),
            ("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.3f}"),
            ("Sortino Ratio", f"{metrics.get('sortino_ratio', 0):.3f}"),
            ("Calmar Ratio", f"{metrics.get('calmar_ratio', 0):.3f}")
        ]
        
        for metric, value in risk_metrics:
            content += f"<tr><td>{metric}</td><td>{value}</td></tr>"
        
        content += """
                        </table>
                    </div>
                </div>
                
                <h3>Risk-Adjusted Performance</h3>
                <p>The strategy demonstrates risk-adjusted returns through various metrics:</p>
                <ul>
                    <li><strong>Sharpe Ratio ({metrics.get('sharpe_ratio', 0):.2f}):</strong> 
                        {'Excellent' if metrics.get('sharpe_ratio', 0) > 1.5 else 'Good' if metrics.get('sharpe_ratio', 0) > 1 else 'Fair'} 
                        risk-adjusted performance</li>
                    <li><strong>Maximum Drawdown ({metrics.get('max_drawdown_pct', 0):.1f}%):</strong> 
                        {'Low' if abs(metrics.get('max_drawdown_pct', 0)) < 10 else 'Moderate' if abs(metrics.get('max_drawdown_pct', 0)) < 20 else 'High'} 
                        maximum loss from peak</li>
                </ul>
            </div>
        </div>
        """
        
        return content
    
    def generate_trade_analysis(self, trade_summary: Dict, detailed_trades: Optional[List[Dict]] = None) -> str:
        content = f"""
        <div class="section">
            <div class="section-header">
                <h2>Trade Analysis</h2>
            </div>
            <div class="section-content">
                <div class="metrics-grid">
                    <div class="metric-card">
                        <div class="metric-value">{trade_summary.get('total_trades', 0)}</div>
                        <div class="metric-label">Total Trades</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">${trade_summary.get('avg_trade_size', 0):,.0f}</div>
                        <div class="metric-label">Avg Trade Size</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">${trade_summary.get('total_commission', 0):.2f}</div>
                        <div class="metric-label">Total Commission</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">${trade_summary.get('total_slippage', 0):.2f}</div>
                        <div class="metric-label">Total Slippage</div>
                    </div>
                </div>
                
                <h3>Transaction Cost Analysis</h3>
                <p>Transaction costs are a critical component of statistical arbitrage strategies:</p>
                <ul>
                    <li>Commission costs: ${trade_summary.get('total_commission', 0):.2f} 
                        ({trade_summary.get('total_commission', 0) / trade_summary.get('total_notional', 1) * 100:.3f}% of notional)</li>
                    <li>Slippage costs: ${trade_summary.get('total_slippage', 0):.2f}</li>
                    <li>Total transaction costs: ${trade_summary.get('total_commission', 0) + trade_summary.get('total_slippage', 0):.2f}</li>
                </ul>
        """
        
        if detailed_trades:
            # Analyze trade timing and distribution
            trade_df = pd.DataFrame(detailed_trades)
            if not trade_df.empty:
                trade_df['timestamp'] = pd.to_datetime(trade_df['timestamp'])
                
                # Calculate some trade statistics
                avg_hold_time = "N/A"  # Would need to match buy/sell pairs
                win_rate = "N/A"       # Would need PnL per trade
                
                content += f"""
                <h3>Trading Pattern Analysis</h3>
                <table class="summary-table">
                    <tr><th>Metric</th><th>Value</th></tr>
                    <tr><td>First Trade</td><td>{trade_df['timestamp'].min().strftime('%Y-%m-%d %H:%M:%S')}</td></tr>
                    <tr><td>Last Trade</td><td>{trade_df['timestamp'].max().strftime('%Y-%m-%d %H:%M:%S')}</td></tr>
                    <tr><td>Average Hold Time</td><td>{avg_hold_time}</td></tr>
                    <tr><td>Win Rate</td><td>{win_rate}</td></tr>
                </table>
                """
        
        content += """
            </div>
        </div>
        """
        
        return content
    
    def generate_methodology_section(self) -> str:
        if not self.config.include_methodology:
            return ""
            
        return """
        <div class="section">
            <div class="section-header">
                <h2>Methodology</h2>
            </div>
            <div class="section-content">
                <div class="methodology">
                    <h3>Statistical Arbitrage Strategy</h3>
                    <p>This backtest implements a pairs trading strategy based on statistical arbitrage principles:</p>
                    
                    <h4>1. Cointegration Analysis</h4>
                    <p>The strategy identifies cointegrated asset pairs using various methods:</p>
                    <ul>
                        <li><strong>OLS Hedge Ratio:</strong> Linear regression to find optimal hedge ratio</li>
                        <li><strong>Recursive Least Squares (RLS):</strong> Adaptive hedge ratio estimation</li>
                        <li><strong>Kalman Filter:</strong> State-space model for dynamic hedge ratio</li>
                        <li><strong>Total Least Squares:</strong> Accounts for errors in both variables</li>
                    </ul>
                    
                    <h4>2. Signal Generation</h4>
                    <p>Trading signals are generated based on:</p>
                    <ul>
                        <li>Z-score of the spread between assets</li>
                        <li>Adaptive window sizing based on market volatility</li>
                        <li>Secondary features (momentum, volatility-adjusted spread)</li>
                        <li>Mean reversion probability estimation</li>
                    </ul>
                    
                    <h4>3. Execution Model</h4>
                    <p>The backtester incorporates realistic trading costs:</p>
                    <ul>
                        <li>Market impact and slippage modeling</li>
                        <li>Commission costs</li>
                        <li>Minimum trade size constraints</li>
                        <li>Position size limits</li>
                    </ul>
                    
                    <h4>4. Risk Management</h4>
                    <p>Risk controls include:</p>
                    <ul>
                        <li>Maximum position size limits</li>
                        <li>Dynamic exit thresholds</li>
                        <li>Drawdown monitoring</li>
                        <li>Volatility-based position sizing</li>
                    </ul>
                </div>
            </div>
        </div>
        """
    
    def embed_image_as_base64(self, image_path: str) -> str:
        try:
            with open(image_path, 'rb') as f:
                encoded = base64.b64encode(f.read()).decode()
            return f"data:image/png;base64,{encoded}"
        except:
            return ""
    
    def generate_charts_section(self, chart_paths: List[str]) -> str:
        if not chart_paths:
            return ""
            
        content = """
        <div class="section">
            <div class="section-header">
                <h2>Performance Charts</h2>
            </div>
            <div class="section-content">
        """
        
        chart_titles = {
            "pnl_curve.png": "Portfolio Performance and Drawdown",
            "spread_analysis.png": "Spread and Z-Score Analysis", 
            "price_series.png": "Asset Price Series",
            "performance_dashboard.png": "Performance Dashboard",
            "parameter_heatmap.png": "Parameter Optimization Heatmap"
        }
        
        for chart_path in chart_paths:
            if os.path.exists(chart_path):
                filename = os.path.basename(chart_path)
                title = chart_titles.get(filename, filename)
                
                # Try to embed image
                base64_img = self.embed_image_as_base64(chart_path)
                if base64_img:
                    content += f"""
                    <div class="chart-container">
                        <h3>{title}</h3>
                        <img src="{base64_img}" alt="{title}">
                    </div>
                    """
                else:
                    content += f"""
                    <div class="chart-container">
                        <h3>{title}</h3>
                        <p>Chart not available: {chart_path}</p>
                    </div>
                    """
        
        content += """
            </div>
        </div>
        """
        
        return content
    
    def generate_risk_warning(self) -> str:
        """Generate risk warning section."""
        return """
        <div class="risk-warning">
            <h3>⚠️ Important Risk Disclosures</h3>
            <p><strong>Backtesting Limitations:</strong> This analysis is based on historical data and simulated trading. 
            Past performance does not guarantee future results. Actual trading may produce different results due to:</p>
            <ul>
                <li>Market microstructure changes</li>
                <li>Liquidity constraints not modeled</li>
                <li>Execution timing differences</li>
                <li>Funding costs and overnight positions</li>
                <li>Regulatory and operational constraints</li>
            </ul>
            <p><strong>Model Risk:</strong> The statistical models used may not capture all market dynamics 
            and could fail during regime changes or extreme market conditions.</p>
        </div>
        """
    
    def generate_comprehensive_report(self, 
                                    metrics: Dict,
                                    trade_summary: Dict,
                                    chart_paths: List[str],
                                    data_summary: Dict,
                                    detailed_trades: Optional[List[Dict]] = None,
                                    optimization_summary: Optional[Dict] = None) -> str:
        """
        Generate comprehensive HTML report.
        
        Args:
            metrics: Performance metrics
            trade_summary: Trade summary statistics
            chart_paths: List of paths to chart images
            data_summary: Summary of input data
            detailed_trades: Detailed trade records
            optimization_summary: Parameter optimization results
            
        Returns:
            HTML report as string
        """
        # Generate content sections
        sections = []
        
        # Executive summary
        sections.append(self.generate_executive_summary(metrics, trade_summary))
        
        # Performance metrics
        sections.append(self.generate_performance_metrics(metrics))
        
        # Trade analysis
        sections.append(self.generate_trade_analysis(trade_summary, detailed_trades))
        
        # Charts
        sections.append(self.generate_charts_section(chart_paths))
        
        # Methodology
        sections.append(self.generate_methodology_section())
        
        # Risk warning
        sections.append(self.generate_risk_warning())
        
        # Optimization results if available
        if optimization_summary:
            sections.append(self._generate_optimization_section(optimization_summary))
        
        # Combine all sections
        content = "\\n".join(sections)
        
        # Create final HTML
        template = Template(self.html_template)
        html_content = template.render(
            title=self.config.title,
            subtitle=self.config.subtitle,
            author=self.config.author,
            generation_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            content=content
        )
        
        return html_content
    
    def _generate_optimization_section(self, optimization_summary: Dict) -> str:
        """Generate parameter optimization section."""
        return f"""
        <div class="section">
            <div class="section-header">
                <h2>Parameter Optimization Results</h2>
            </div>
            <div class="section-content">
                <div class="metrics-grid">
                    <div class="metric-card">
                        <div class="metric-value">{optimization_summary.get('total_parameter_sets_tested', 0)}</div>
                        <div class="metric-label">Parameter Sets Tested</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">{optimization_summary.get('best_score', 0):.3f}</div>
                        <div class="metric-label">Best Score</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">{optimization_summary.get('walk_forward_periods', 0)}</div>
                        <div class="metric-label">WF Periods</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">{optimization_summary.get('monte_carlo_success_rate', 0)*100:.1f}%</div>
                        <div class="metric-label">MC Success Rate</div>
                    </div>
                </div>
                
                <h3>Optimal Parameters</h3>
                <table class="summary-table">
                    <tr><th>Parameter</th><th>Value</th></tr>
        """
        
        if 'best_parameters' in optimization_summary:
            for param, value in optimization_summary['best_parameters'].items():
                html_content += f"<tr><td>{param.replace('_', ' ').title()}</td><td>{value}</td></tr>"
        
        html_content += """
                </table>
                
                <p><strong>Robustness Analysis:</strong> The optimization process included walk-forward analysis 
                and Monte Carlo validation to ensure parameter stability across different market conditions.</p>
            </div>
        </div>
        """
        
        return html_content
    
    def save_report(self, html_content: str, filename: str) -> str:
        filepath = filename if filename.endswith('.html') else f"{filename}.html"
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
        return filepath


def generate_tearsheet(results_dir: str = "results", 
                      output_filename: str = "backtest_report.html") -> str:
    print("generating tearsheet...")
    
    # Load results files
    metrics = {}
    trade_summary = {}
    detailed_trades = []
    optimization_summary = {}
    
    # Load performance metrics
    metrics_file = os.path.join(results_dir, "performance_metrics.json")
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        print("loaded metrics")
    
    # Load trade summary
    trade_file = os.path.join(results_dir, "trade_summary.json")
    if os.path.exists(trade_file):
        with open(trade_file, 'r') as f:
            trade_summary = json.load(f)
        print("loaded trades")
    
    # Load detailed trades
    detailed_trades_file = os.path.join(results_dir, "detailed_trades.json")
    if os.path.exists(detailed_trades_file):
        with open(detailed_trades_file, 'r') as f:
            detailed_trades = json.load(f)
        print("✓ Loaded detailed trades")
    
    # Load optimization summary
    opt_file = os.path.join(results_dir, "optimization", "optimization_summary.json")
    if os.path.exists(opt_file):
        with open(opt_file, 'r') as f:
            optimization_summary = json.load(f)
        print("✓ Loaded optimization results")
    
    # Find chart files
    chart_extensions = ['.png', '.jpg', '.jpeg']
    chart_paths = []
    
    plots_dir = os.path.join(results_dir, "plots")
    if os.path.exists(plots_dir):
        for file in os.listdir(plots_dir):
            if any(file.lower().endswith(ext) for ext in chart_extensions):
                chart_paths.append(os.path.join(plots_dir, file))
    
    print(f"✓ Found {len(chart_paths)} chart files")
    
    # Create data summary
    data_summary = {
        "description": "Backtest results from statistical arbitrage strategy",
        "charts_available": len(chart_paths),
        "has_optimization": bool(optimization_summary)
    }
    
    # Generate report
    config = ReportConfig(
        title="Statistical Arbitrage Backtest Report",
        subtitle="Professional Quantitative Analysis & Performance Review",
        author="Quantitative Research Team"
    )
    
    generator = PerformanceReportGenerator(config)
    
    html_content = generator.generate_comprehensive_report(
        metrics=metrics,
        trade_summary=trade_summary,
        chart_paths=chart_paths,
        data_summary=data_summary,
        detailed_trades=detailed_trades,
        optimization_summary=optimization_summary
    )
    
    # Save report
    report_path = os.path.join(results_dir, output_filename)
    generator.save_report(html_content, report_path)
    
    print(f"✓ Professional tearsheet generated: {report_path}")
    
    return report_path


if __name__ == "__main__":
    print("=== Professional Reporting ===")
    
    os.makedirs("results/demo", exist_ok=True)
    
    # Mock metrics
    demo_metrics = {
        "total_return_pct": 15.5,
        "annualized_return_pct": 18.3,
        "annualized_volatility_pct": 14.8,
        "sharpe_ratio": 1.23,
        "sortino_ratio": 1.67,
        "calmar_ratio": 2.23,
        "max_drawdown_pct": -8.2,
        "win_rate_pct": 65.0,
        "final_pnl": 15500.0,
        "final_equity": 115500.0
    }
    
    # Mock trade summary
    demo_trade_summary = {
        "total_trades": 45,
        "avg_trade_size": 5000.0,
        "total_commission": 225.50,
        "total_slippage": 125.25,
        "total_notional": 225000.0,
        "buy_sell_ratio": 1.02
    }
    
    # Save demo files
    with open("results/demo/performance_metrics.json", "w") as f:
        json.dump(demo_metrics, f, indent=2)
    
    with open("results/demo/trade_summary.json", "w") as f:
        json.dump(demo_trade_summary, f, indent=2)
    
    # Generate report
    report_path = generate_tearsheet("results/demo", "demo_report.html")
    
    print(f"Demo report generated: {report_path}")
    print("Open the HTML file in a web browser to view the professional tearsheet.")