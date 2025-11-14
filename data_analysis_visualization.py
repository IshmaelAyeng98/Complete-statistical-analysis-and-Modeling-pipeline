"""
Comprehensive Data Analysis and Visualization Pipeline
======================================================

This module provides a complete framework for:
- Exploratory Data Analysis (EDA)
- Statistical Analysis (parametric & non-parametric)
- Time Series Analysis
- Advanced Visualizations
- Statistical Testing
- Report Generation

Author: Data Science Team
Date: November 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.signal import welch, periodogram
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
import warnings
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from pathlib import Path
from datetime import datetime
import itertools

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

class ExploratoryDataAnalysis:
    """
    Comprehensive Exploratory Data Analysis toolkit
    Provides methods for understanding data structure, distributions, and relationships
    """
    
    def __init__(self, data: pd.DataFrame, output_dir: str = './eda_outputs'):
        """
        Initialize EDA analyzer
        
        Args:
            data: Input DataFrame
            output_dir: Directory to save outputs
        """
        self.data = data.copy()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized EDA for dataset with shape {data.shape}")
    
    def generate_summary_statistics(self) -> pd.DataFrame:
        """
        Generate comprehensive summary statistics
        
        Returns:
            DataFrame with summary statistics
        """
        logger.info("Generating summary statistics...")
        
        # Separate numeric and categorical columns
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        categorical_cols = self.data.select_dtypes(include=['object', 'category']).columns
        
        # Numeric summary
        numeric_summary = self.data[numeric_cols].describe().T
        
        # Add additional statistics
        numeric_summary['missing'] = self.data[numeric_cols].isnull().sum()
        numeric_summary['missing_pct'] = (numeric_summary['missing'] / len(self.data)) * 100
        numeric_summary['skewness'] = self.data[numeric_cols].skew()
        numeric_summary['kurtosis'] = self.data[numeric_cols].kurtosis()
        
        # Add IQR (Interquartile Range)
        numeric_summary['IQR'] = numeric_summary['75%'] - numeric_summary['25%']
        
        # Detect outliers using IQR method
        for col in numeric_cols:
            Q1 = numeric_summary.loc[col, '25%']
            Q3 = numeric_summary.loc[col, '75%']
            IQR = numeric_summary.loc[col, 'IQR']
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = ((self.data[col] < lower_bound) | (self.data[col] > upper_bound)).sum()
            numeric_summary.loc[col, 'outliers'] = outliers
            numeric_summary.loc[col, 'outliers_pct'] = (outliers / len(self.data)) * 100
        
        # Categorical summary
        if len(categorical_cols) > 0:
            categorical_summary = pd.DataFrame(index=categorical_cols)
            categorical_summary['unique_values'] = self.data[categorical_cols].nunique()
            categorical_summary['missing'] = self.data[categorical_cols].isnull().sum()
            categorical_summary['missing_pct'] = (categorical_summary['missing'] / len(self.data)) * 100
            categorical_summary['most_frequent'] = self.data[categorical_cols].mode().iloc[0]
            categorical_summary['most_frequent_count'] = [
                self.data[col].value_counts().iloc[0] for col in categorical_cols
            ]
        
        # Save to file
        numeric_summary.to_csv(self.output_dir / 'numeric_summary.csv')
        if len(categorical_cols) > 0:
            categorical_summary.to_csv(self.output_dir / 'categorical_summary.csv')
        
        logger.info(f"Summary statistics saved to {self.output_dir}")
        
        return numeric_summary
    
    def plot_distributions(self, columns: Optional[List[str]] = None,
                          figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Plot distributions for numeric columns
        
        Args:
            columns: List of columns to plot (None = all numeric columns)
            figsize: Figure size
        """
        logger.info("Plotting distributions...")
        
        # Get numeric columns
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Filter to only numeric columns that exist
        columns = [col for col in columns if col in self.data.columns and 
                  pd.api.types.is_numeric_dtype(self.data[col])]
        
        if len(columns) == 0:
            logger.warning("No numeric columns to plot")
            return
        
        # Calculate grid size
        n_cols = min(3, len(columns))
        n_rows = (len(columns) - 1) // n_cols + 1
        
        # Create figure
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_rows * n_cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        # Plot each column
        for idx, col in enumerate(columns):
            ax = axes[idx]
            
            # Remove NaN values
            data_clean = self.data[col].dropna()
            
            if len(data_clean) == 0:
                ax.text(0.5, 0.5, f'{col}\n(No data)', 
                       ha='center', va='center', transform=ax.transAxes)
                continue
            
            # Histogram with KDE
            ax.hist(data_clean, bins=30, alpha=0.7, color='skyblue', 
                   edgecolor='black', density=True, label='Histogram')
            
            # KDE plot
            try:
                data_clean.plot.kde(ax=ax, color='red', linewidth=2, label='KDE')
            except:
                pass
            
            # Add mean and median lines
            mean_val = data_clean.mean()
            median_val = data_clean.median()
            
            ax.axvline(mean_val, color='green', linestyle='--', 
                      linewidth=2, label=f'Mean: {mean_val:.2f}')
            ax.axvline(median_val, color='orange', linestyle='--', 
                      linewidth=2, label=f'Median: {median_val:.2f}')
            
            ax.set_title(f'Distribution of {col}', fontsize=10, fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel('Density')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        
        # Remove empty subplots
        for idx in range(len(columns), len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Distribution plots saved to {self.output_dir}/distributions.png")
    
    def plot_correlation_matrix(self, method: str = 'pearson',
                               figsize: Tuple[int, int] = (12, 10)) -> pd.DataFrame:
        """
        Plot correlation matrix heatmap
        
        Args:
            method: Correlation method ('pearson', 'spearman', 'kendall')
            figsize: Figure size
            
        Returns:
            Correlation matrix DataFrame
        """
        logger.info(f"Computing {method} correlation matrix...")
        
        # Get numeric columns only
        numeric_data = self.data.select_dtypes(include=[np.number])
        
        if numeric_data.shape[1] < 2:
            logger.warning("Need at least 2 numeric columns for correlation")
            return pd.DataFrame()
        
        # Calculate correlation
        corr_matrix = numeric_data.corr(method=method)
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Create heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # Mask upper triangle
        
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                   cmap='coolwarm', center=0, square=True, linewidths=1,
                   cbar_kws={"shrink": 0.8}, ax=ax, vmin=-1, vmax=1)
        
        ax.set_title(f'{method.capitalize()} Correlation Matrix', 
                    fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'correlation_matrix_{method}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save correlation matrix
        corr_matrix.to_csv(self.output_dir / f'correlation_matrix_{method}.csv')
        
        logger.info(f"Correlation matrix saved to {self.output_dir}")
        
        return corr_matrix
    
    def plot_missing_data(self, figsize: Tuple[int, int] = (12, 6)) -> None:
        """
        Visualize missing data patterns
        
        Args:
            figsize: Figure size
        """
        logger.info("Analyzing missing data...")
        
        # Calculate missing data
        missing = self.data.isnull().sum()
        missing_pct = (missing / len(self.data)) * 100
        
        # Filter columns with missing data
        missing_data = pd.DataFrame({
            'count': missing[missing > 0],
            'percentage': missing_pct[missing > 0]
        }).sort_values('count', ascending=False)
        
        if len(missing_data) == 0:
            logger.info("No missing data found!")
            return
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot 1: Bar chart of missing counts
        missing_data['count'].plot(kind='bar', ax=ax1, color='coral', edgecolor='black')
        ax1.set_title('Missing Data Count by Column', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Columns')
        ax1.set_ylabel('Number of Missing Values')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Percentage chart
        missing_data['percentage'].plot(kind='bar', ax=ax2, color='skyblue', edgecolor='black')
        ax2.set_title('Missing Data Percentage by Column', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Columns')
        ax2.set_ylabel('Percentage Missing (%)')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'missing_data.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save missing data summary
        missing_data.to_csv(self.output_dir / 'missing_data_summary.csv')
        
        logger.info(f"Missing data analysis saved to {self.output_dir}")
    
    def plot_box_plots(self, columns: Optional[List[str]] = None,
                      figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Create box plots to identify outliers
        
        Args:
            columns: List of columns to plot
            figsize: Figure size
        """
        logger.info("Creating box plots...")
        
        # Get numeric columns
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(columns) == 0:
            logger.warning("No numeric columns to plot")
            return
        
        # Calculate grid size
        n_cols = min(3, len(columns))
        n_rows = (len(columns) - 1) // n_cols + 1
        
        # Create figure
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_rows * n_cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        # Plot each column
        for idx, col in enumerate(columns):
            ax = axes[idx]
            
            # Create box plot
            bp = ax.boxplot(self.data[col].dropna(), vert=True, patch_artist=True,
                           boxprops=dict(facecolor='lightblue', alpha=0.7),
                           medianprops=dict(color='red', linewidth=2),
                           whiskerprops=dict(color='blue', linewidth=1.5),
                           capprops=dict(color='blue', linewidth=1.5))
            
            ax.set_title(f'Box Plot: {col}', fontsize=10, fontweight='bold')
            ax.set_ylabel(col)
            ax.grid(True, alpha=0.3, axis='y')
        
        # Remove empty subplots
        for idx in range(len(columns), len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'box_plots.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Box plots saved to {self.output_dir}")
    
    def plot_pairwise_relationships(self, columns: Optional[List[str]] = None,
                                   hue: Optional[str] = None,
                                   sample_size: Optional[int] = 1000) -> None:
        """
        Create pairwise scatter plots (pairplot)
        
        Args:
            columns: List of columns to include
            hue: Column to color by
            sample_size: Sample size for large datasets
        """
        logger.info("Creating pairwise relationship plots...")
        
        # Get numeric columns
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()[:5]
        
        if len(columns) < 2:
            logger.warning("Need at least 2 columns for pairplot")
            return
        
        # Sample data if too large
        plot_data = self.data[columns].copy()
        if hue and hue in self.data.columns:
            plot_data[hue] = self.data[hue]
        
        if sample_size and len(plot_data) > sample_size:
            plot_data = plot_data.sample(sample_size, random_state=42)
            logger.info(f"Sampled {sample_size} rows for pairplot")
        
        # Create pairplot
        try:
            g = sns.pairplot(plot_data, hue=hue, diag_kind='kde', 
                           plot_kws={'alpha': 0.6, 's': 30},
                           diag_kws={'alpha': 0.7})
            
            g.fig.suptitle('Pairwise Relationships', y=1.01, fontsize=14, fontweight='bold')
            
            plt.savefig(self.output_dir / 'pairplot.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Pairplot saved to {self.output_dir}")
        except Exception as e:
            logger.error(f"Error creating pairplot: {e}")
    
    def generate_full_report(self) -> Dict[str, Any]:
        """
        Generate complete EDA report with all analyses
        
        Returns:
            Dictionary with all analysis results
        """
        logger.info("=" * 80)
        logger.info("GENERATING COMPLETE EDA REPORT")
        logger.info("=" * 80)
        
        results = {}
        
        # 1. Summary statistics
        results['summary_statistics'] = self.generate_summary_statistics()
        
        # 2. Distribution plots
        self.plot_distributions()
        
        # 3. Correlation analysis
        results['correlation_pearson'] = self.plot_correlation_matrix('pearson')
        results['correlation_spearman'] = self.plot_correlation_matrix('spearman')
        
        # 4. Missing data analysis
        self.plot_missing_data()
        
        # 5. Box plots for outlier detection
        self.plot_box_plots()
        
        # 6. Pairwise relationships
        self.plot_pairwise_relationships()
        
        logger.info("=" * 80)
        logger.info(f"EDA REPORT COMPLETE - All outputs saved to {self.output_dir}")
        logger.info("=" * 80)
        
        return results


# ============================================================================
# STATISTICAL ANALYSIS
# ============================================================================

class StatisticalAnalyzer:
    """
    Comprehensive statistical testing and analysis
    Includes parametric and non-parametric tests
    """
    
    def __init__(self, data: pd.DataFrame, output_dir: str = './statistical_outputs'):
        """
        Initialize statistical analyzer
        
        Args:
            data: Input DataFrame
            output_dir: Directory to save outputs
        """
        self.data = data.copy()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Initialized Statistical Analyzer")
    
    def test_normality(self, column: str, alpha: float = 0.05) -> Dict[str, Any]:
        """
        Test if data follows normal distribution using multiple tests
        
        Args:
            column: Column name to test
            alpha: Significance level
            
        Returns:
            Dictionary with test results
        """
        logger.info(f"Testing normality for {column}...")
        
        data = self.data[column].dropna()
        
        results = {}
        
        # 1. Shapiro-Wilk test (best for small samples < 5000)
        if len(data) <= 5000:
            stat, p_value = stats.shapiro(data)
            results['shapiro_wilk'] = {
                'statistic': stat,
                'p_value': p_value,
                'is_normal': p_value > alpha
            }
        
        # 2. Kolmogorov-Smirnov test
        stat, p_value = stats.kstest(data, 'norm', args=(data.mean(), data.std()))
        results['kolmogorov_smirnov'] = {
            'statistic': stat,
            'p_value': p_value,
            'is_normal': p_value > alpha
        }
        
        # 3. Anderson-Darling test
        result = stats.anderson(data, dist='norm')
        results['anderson_darling'] = {
            'statistic': result.statistic,
            'critical_values': result.critical_values.tolist(),
            'significance_levels': result.significance_level.tolist()
        }
        
        # 4. D'Agostino's K-squared test
        if len(data) >= 20:
            stat, p_value = stats.normaltest(data)
            results['dagostino_k2'] = {
                'statistic': stat,
                'p_value': p_value,
                'is_normal': p_value > alpha
            }
        
        # Visual assessment
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Histogram with normal curve
        ax = axes[0]
        ax.hist(data, bins=30, density=True, alpha=0.7, color='skyblue', edgecolor='black')
        mu, sigma = data.mean(), data.std()
        x = np.linspace(data.min(), data.max(), 100)
        ax.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='Normal PDF')
        ax.set_title('Histogram vs Normal Distribution')
        ax.set_xlabel(column)
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Q-Q plot
        ax = axes[1]
        stats.probplot(data, dist="norm", plot=ax)
        ax.set_title('Q-Q Plot')
        ax.grid(True, alpha=0.3)
        
        # Box plot
        ax = axes[2]
        ax.boxplot(data, vert=True)
        ax.set_title('Box Plot')
        ax.set_ylabel(column)
        ax.grid(True, alpha=0.3)
        
        plt.suptitle(f'Normality Assessment: {column}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / f'normality_test_{column}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Normality tests completed for {column}")
        
        return results
    
    def compare_two_groups(self, group_col: str, value_col: str, 
                          paired: bool = False, alpha: float = 0.05) -> Dict[str, Any]:
        """
        Compare two groups using appropriate statistical tests
        
        Args:
            group_col: Column with group labels (must have 2 unique values)
            value_col: Column with values to compare
            paired: Whether data is paired
            alpha: Significance level
            
        Returns:
            Dictionary with test results
        """
        logger.info(f"Comparing groups in {group_col} for {value_col}...")
        
        # Get groups
        groups = self.data[group_col].unique()
        if len(groups) != 2:
            raise ValueError(f"Expected 2 groups, got {len(groups)}")
        
        group1_data = self.data[self.data[group_col] == groups[0]][value_col].dropna()
        group2_data = self.data[self.data[group_col] == groups[1]][value_col].dropna()
        
        results = {
            'group1_name': str(groups[0]),
            'group2_name': str(groups[1]),
            'group1_n': len(group1_data),
            'group2_n': len(group2_data),
            'group1_mean': group1_data.mean(),
            'group2_mean': group2_data.mean(),
            'group1_std': group1_data.std(),
            'group2_std': group2_data.std(),
            'group1_median': group1_data.median(),
            'group2_median': group2_data.median()
        }
        
        # Test normality for both groups
        _, p1 = stats.shapiro(group1_data) if len(group1_data) <= 5000 else stats.kstest(group1_data, 'norm')
        _, p2 = stats.shapiro(group2_data) if len(group2_data) <= 5000 else stats.kstest(group2_data, 'norm')
        
        both_normal = (p1 > alpha) and (p2 > alpha)
        
        # Levene's test for equal variances
        stat, p_value = stats.levene(group1_data, group2_data)
        equal_variances = p_value > alpha
        
        results['equal_variances_test'] = {
            'statistic': stat,
            'p_value': p_value,
            'equal_variances': equal_variances
        }
        
        # Choose appropriate test
        if paired:
            if both_normal:
                # Paired t-test
                stat, p_value = stats.ttest_rel(group1_data, group2_data)
                test_name = 'Paired t-test'
            else:
                # Wilcoxon signed-rank test
                stat, p_value = stats.wilcoxon(group1_data, group2_data)
                test_name = 'Wilcoxon signed-rank test'
        else:
            if both_normal:
                # Independent t-test
                stat, p_value = stats.ttest_ind(group1_data, group2_data, 
                                               equal_var=equal_variances)
                test_name = 'Independent t-test' if equal_variances else "Welch's t-test"
            else:
                # Mann-Whitney U test
                stat, p_value = stats.mannwhitneyu(group1_data, group2_data, 
                                                  alternative='two-sided')
                test_name = 'Mann-Whitney U test'
        
        results['test_used'] = test_name
        results['statistic'] = stat
        results['p_value'] = p_value
        results['significant'] = p_value < alpha
        
        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt((group1_data.std()**2 + group2_data.std()**2) / 2)
        cohens_d = (group1_data.mean() - group2_data.mean()) / pooled_std
        results['cohens_d'] = cohens_d
        
        # Visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Box plot comparison
        ax = axes[0]
        bp = ax.boxplot([group1_data, group2_data], labels=[groups[0], groups[1]],
                        patch_artist=True, showmeans=True,
                        boxprops=dict(facecolor='lightblue', alpha=0.7),
                        medianprops=dict(color='red', linewidth=2),
                        meanprops=dict(marker='D', markerfacecolor='green', markersize=8))
        ax.set_title('Box Plot Comparison')
        ax.set_ylabel(value_col)
        ax.grid(True, alpha=0.3)
        
        # Violin plot
        ax = axes[1]
        data_plot = pd.DataFrame({
            group_col: [groups[0]] * len(group1_data) + [groups[1]] * len(group2_data),
            value_col: list(group1_data) + list(group2_data)
        })
        sns.violinplot(data=data_plot, x=group_col, y=value_col, ax=ax)
        ax.set_title('Violin Plot Comparison')
        ax.grid(True, alpha=0.3)
        
        # Distribution comparison
        ax = axes[2]
        ax.hist(group1_data, bins=30, alpha=0.5, label=groups[0], color='blue', density=True)
        ax.hist(group2_data, bins=30, alpha=0.5, label=groups[1], color='red', density=True)
        ax.set_title('Distribution Comparison')
        ax.set_xlabel(value_col)
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.suptitle(f'{test_name}: {value_col} by {group_col}\n'
                    f'p-value = {p_value:.4f}, Cohen\'s d = {cohens_d:.3f}',
                    fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / f'group_comparison_{group_col}_{value_col}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Group comparison completed: {test_name}, p-value = {p_value:.4f}")
        
        return results
    
    def compare_multiple_groups(self, group_col: str, value_col: str,
                               alpha: float = 0.05) -> Dict[str, Any]:
        """
        Compare multiple groups (3 or more) using ANOVA or Kruskal-Wallis
        
        Args:
            group_col: Column with group labels
            value_col: Column with values to compare
            alpha: Significance level
            
        Returns:
            Dictionary with test results
        """
        logger.info(f"Comparing multiple groups in {group_col} for {value_col}...")
        
        # Get groups
        groups = self.data[group_col].unique()
        if len(groups) < 3:
            raise ValueError(f"Need at least 3 groups, got {len(groups)}")
        
        # Prepare data for each group
        group_data = [self.data[self.data[group_col] == g][value_col].dropna() 
                     for g in groups]
        
        results = {
            'n_groups': len(groups),
            'group_names': [str(g) for g in groups],
            'group_sizes': [len(gd) for gd in group_data],
            'group_means': [gd.mean() for gd in group_data],
            'group_stds': [gd.std() for gd in group_data]
        }
        
        # Test assumptions
        # 1. Test normality for each group
        normality_tests = []
        for gd in group_data:
            if len(gd) > 0:
                _, p = stats.shapiro(gd) if len(gd) <= 5000 else stats.kstest(gd, 'norm')
                normality_tests.append(p > alpha)
        
        all_normal = all(normality_tests)
        
        # 2. Test homogeneity of variances (Levene's test)
        stat, p_value = stats.levene(*group_data)
        equal_variances = p_value > alpha
        
        results['levene_test'] = {
            'statistic': stat,
            'p_value': p_value,
            'equal_variances': equal_variances
        }
        
        # Choose appropriate test
        if all_normal and equal_variances:
            # One-way ANOVA
            stat, p_value = stats.f_oneway(*group_data)
            test_name = 'One-way ANOVA'
        else:
            # Kruskal-Wallis H test (non-parametric alternative)
            stat, p_value = stats.kruskal(*group_data)
            test_name = 'Kruskal-Wallis H test'
        
        results['test_used'] = test_name
        results['statistic'] = stat
        results['p_value'] = p_value
        results['significant'] = p_value < alpha
        
        # Post-hoc tests if significant
        if p_value < alpha:
            logger.info("Significant result - performing post-hoc tests...")
            
            # Pairwise comparisons
            pairwise_results = []
            for i, j in itertools.combinations(range(len(groups)), 2):
                if all_normal:
                    # t-test
                    stat, p = stats.ttest_ind(group_data[i], group_data[j])
                else:
                    # Mann-Whitney U
                    stat, p = stats.mannwhitneyu(group_data[i], group_data[j])
                
                # Bonferroni correction
                p_corrected = min(p * len(groups) * (len(groups) - 1) / 2, 1.0)
                
                pairwise_results.append({
                    'group1': str(groups[i]),
                    'group2': str(groups[j]),
                    'p_value': p,
                    'p_value_corrected': p_corrected,
                    'significant': p_corrected < alpha
                })
            
            results['pairwise_comparisons'] = pairwise_results
        
        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Box plot for all groups
        ax = axes[0]
        bp = ax.boxplot(group_data, labels=[str(g) for g in groups],
                       patch_artist=True, showmeans=True,
                       boxprops=dict(facecolor='lightblue', alpha=0.7),
                       medianprops=dict(color='red', linewidth=2))
        ax.set_title('Box Plot: All Groups')
        ax.set_xlabel(group_col)
        ax.set_ylabel(value_col)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
        
        # Violin plot
        ax = axes[1]
        data_plot = pd.DataFrame({
            group_col: [g for g, gd in zip(groups, group_data) for _ in gd],
            value_col: [v for gd in group_data for v in gd]
        })
        sns.violinplot(data=data_plot, x=group_col, y=value_col, ax=ax)
        ax.set_title('Violin Plot: All Groups')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
        
        plt.suptitle(f'{test_name}\n'
                    f'p-value = {p_value:.4f}{"*" if p_value < alpha else ""}',
                    fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / f'multiple_group_comparison_{group_col}_{value_col}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Multiple group comparison completed: {test_name}, p-value = {p_value:.4f}")
        
        return results
    
    def correlation_analysis(self, col1: str, col2: str, 
                           method: str = 'pearson') -> Dict[str, Any]:
        """
        Analyze correlation between two variables
        
        Args:
            col1: First column name
            col2: Second column name
            method: Correlation method ('pearson', 'spearman', 'kendall')
            
        Returns:
            Dictionary with correlation results
        """
        logger.info(f"Computing {method} correlation between {col1} and {col2}...")
        
        # Remove missing values
        data_clean = self.data[[col1, col2]].dropna()
        
        # Compute correlation
        if method == 'pearson':
            corr, p_value = stats.pearsonr(data_clean[col1], data_clean[col2])
        elif method == 'spearman':
            corr, p_value = stats.spearmanr(data_clean[col1], data_clean[col2])
        elif method == 'kendall':
            corr, p_value = stats.kendalltau(data_clean[col1], data_clean[col2])
        else:
            raise ValueError(f"Unknown method: {method}")
        
        results = {
            'method': method,
            'correlation': corr,
            'p_value': p_value,
            'n_samples': len(data_clean),
            'significant': p_value < 0.05
        }
        
        # Interpret correlation strength
        abs_corr = abs(corr)
        if abs_corr < 0.3:
            strength = 'weak'
        elif abs_corr < 0.7:
            strength = 'moderate'
        else:
            strength = 'strong'
        
        results['strength'] = strength
        
        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Scatter plot with regression line
        ax = axes[0]
        ax.scatter(data_clean[col1], data_clean[col2], alpha=0.5, s=30)
        
        # Add regression line
        z = np.polyfit(data_clean[col1], data_clean[col2], 1)
        p = np.poly1d(z)
        ax.plot(data_clean[col1], p(data_clean[col1]), "r--", linewidth=2, 
               label=f'y = {z[0]:.3f}x + {z[1]:.3f}')
        
        ax.set_xlabel(col1)
        ax.set_ylabel(col2)
        ax.set_title(f'Scatter Plot with Regression Line\n'
                    f'{method.capitalize()} r = {corr:.3f}, p = {p_value:.4f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Hexbin plot for density
        ax = axes[1]
        hb = ax.hexbin(data_clean[col1], data_clean[col2], gridsize=30, cmap='YlOrRd')
        ax.set_xlabel(col1)
        ax.set_ylabel(col2)
        ax.set_title('Density Plot (Hexbin)')
        plt.colorbar(hb, ax=ax, label='Count')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'correlation_{col1}_{col2}_{method}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Correlation analysis completed: r = {corr:.3f}, p = {p_value:.4f}")
        
        return results


# ============================================================================
# Continue in next part due to length...
# ============================================================================
