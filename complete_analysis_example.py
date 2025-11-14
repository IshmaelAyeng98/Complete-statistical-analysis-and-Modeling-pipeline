"""
Complete Data Analysis Example
===============================

This script demonstrates the complete data analysis pipeline including:
- Exploratory Data Analysis (EDA)
- Statistical Testing
- Time Series Analysis
- Advanced Visualizations

Author: Data Science Team
Date: November 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import logging

# Import our custom modules
from data_analysis_visualization import ExploratoryDataAnalysis, StatisticalAnalyzer
from time_series_analysis import TimeSeriesAnalyzer
from advanced_visualization import AdvancedVisualizer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# GENERATE SAMPLE DATA
# ============================================================================

def generate_sample_clinical_data(n_samples: int = 500) -> pd.DataFrame:
    """
    Generate realistic clinical/medical research data
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        DataFrame with sample data
    """
    np.random.seed(42)
    
    # Generate demographic data
    data = {
        'subject_id': [f'SUB_{i:04d}' for i in range(n_samples)],
        'age': np.random.normal(65, 15, n_samples).clip(18, 95),
        'sex': np.random.choice(['M', 'F'], n_samples),
        'education_years': np.random.normal(14, 3, n_samples).clip(0, 22),
        'bmi': np.random.normal(26, 5, n_samples).clip(15, 50),
    }
    
    # Generate diagnostic groups (AD, MCI, CN)
    groups = np.random.choice(['AD', 'MCI', 'CN'], n_samples, p=[0.3, 0.4, 0.3])
    data['diagnosis'] = groups
    
    # Generate cognitive scores (dependent on diagnosis)
    base_mmse = {'AD': 20, 'MCI': 26, 'CN': 29}
    data['MMSE'] = [np.random.normal(base_mmse[g], 3, 1)[0] for g in groups]
    data['MMSE'] = np.clip(data['MMSE'], 0, 30)
    
    # Generate biomarker data (correlated with diagnosis)
    base_abeta = {'AD': 400, 'MCI': 600, 'CN': 800}
    data['CSF_Abeta'] = [np.random.normal(base_abeta[g], 150, 1)[0] for g in groups]
    data['CSF_Abeta'] = np.clip(data['CSF_Abeta'], 100, 1500)
    
    # Generate brain volume (correlated with age and diagnosis)
    base_volume = {'AD': 900, 'MCI': 1000, 'CN': 1100}
    data['hippocampus_volume'] = [
        np.random.normal(base_volume[g], 80, 1)[0] - data['age'][i] * 2
        for i, g in enumerate(groups)
    ]
    data['hippocampus_volume'] = np.clip(data['hippocampus_volume'], 500, 1400)
    
    # Generate clinical measurements
    data['blood_pressure_sys'] = np.random.normal(130, 20, n_samples)
    data['blood_pressure_dia'] = np.random.normal(80, 10, n_samples)
    data['cholesterol'] = np.random.normal(200, 40, n_samples)
    
    # Add some missing values to make it realistic
    df = pd.DataFrame(data)
    missing_mask = np.random.random(df.shape) < 0.05  # 5% missing
    df = df.mask(missing_mask)
    
    logger.info(f"Generated sample clinical data with {n_samples} subjects")
    
    return df


def generate_sample_time_series(n_days: int = 365) -> pd.Series:
    """
    Generate realistic time series data (e.g., daily patient visits)
    
    Args:
        n_days: Number of days to generate
        
    Returns:
        Time series as pandas Series
    """
    np.random.seed(42)
    
    # Generate dates
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='D')
    
    # Create components
    # 1. Trend (increasing over time)
    trend = np.linspace(50, 80, n_days)
    
    # 2. Weekly seasonality
    weekly_pattern = 10 * np.sin(2 * np.pi * np.arange(n_days) / 7)
    
    # 3. Yearly seasonality (flu season in winter)
    yearly_pattern = 15 * np.sin(2 * np.pi * (np.arange(n_days) - 60) / 365)
    
    # 4. Random noise
    noise = np.random.normal(0, 5, n_days)
    
    # Combine components
    values = trend + weekly_pattern + yearly_pattern + noise
    values = np.maximum(values, 0)  # Ensure non-negative
    
    # Create series
    ts = pd.Series(values, index=dates, name='Daily_Patient_Visits')
    
    logger.info(f"Generated time series with {n_days} observations")
    
    return ts


# ============================================================================
# EXAMPLE 1: EXPLORATORY DATA ANALYSIS
# ============================================================================

def example_exploratory_analysis():
    """
    Example: Complete exploratory data analysis
    """
    logger.info("=" * 80)
    logger.info("EXAMPLE 1: EXPLORATORY DATA ANALYSIS")
    logger.info("=" * 80)
    
    # Generate sample data
    data = generate_sample_clinical_data(n_samples=500)
    
    # Initialize EDA analyzer
    eda = ExploratoryDataAnalysis(data, output_dir='./outputs/eda')
    
    # Generate complete EDA report
    results = eda.generate_full_report()
    
    logger.info("\nEDA Summary:")
    logger.info(f"  Number of samples: {len(data)}")
    logger.info(f"  Number of features: {data.shape[1]}")
    logger.info(f"  Missing data: {data.isnull().sum().sum()} values")
    
    return results


# ============================================================================
# EXAMPLE 2: STATISTICAL ANALYSIS
# ============================================================================

def example_statistical_analysis():
    """
    Example: Statistical hypothesis testing
    """
    logger.info("=" * 80)
    logger.info("EXAMPLE 2: STATISTICAL ANALYSIS")
    logger.info("=" * 80)
    
    # Generate sample data
    data = generate_sample_clinical_data(n_samples=500)
    
    # Initialize statistical analyzer
    stats_analyzer = StatisticalAnalyzer(data, output_dir='./outputs/statistics')
    
    results = {}
    
    # 1. Test normality of MMSE scores
    logger.info("\n1. Testing normality of MMSE scores...")
    results['normality_mmse'] = stats_analyzer.test_normality('MMSE')
    
    # 2. Compare hippocampus volume between sexes
    logger.info("\n2. Comparing hippocampus volume between sexes...")
    results['sex_comparison'] = stats_analyzer.compare_two_groups(
        group_col='sex',
        value_col='hippocampus_volume',
        paired=False
    )
    
    logger.info(f"   Test used: {results['sex_comparison']['test_used']}")
    logger.info(f"   p-value: {results['sex_comparison']['p_value']:.4f}")
    logger.info(f"   Significant: {results['sex_comparison']['significant']}")
    
    # 3. Compare MMSE across diagnostic groups
    logger.info("\n3. Comparing MMSE across diagnostic groups...")
    results['diagnosis_comparison'] = stats_analyzer.compare_multiple_groups(
        group_col='diagnosis',
        value_col='MMSE'
    )
    
    logger.info(f"   Test used: {results['diagnosis_comparison']['test_used']}")
    logger.info(f"   p-value: {results['diagnosis_comparison']['p_value']:.4f}")
    logger.info(f"   Significant: {results['diagnosis_comparison']['significant']}")
    
    # 4. Correlation between age and hippocampus volume
    logger.info("\n4. Analyzing correlation between age and hippocampus volume...")
    results['correlation'] = stats_analyzer.correlation_analysis(
        col1='age',
        col2='hippocampus_volume',
        method='pearson'
    )
    
    logger.info(f"   Correlation: {results['correlation']['correlation']:.3f}")
    logger.info(f"   p-value: {results['correlation']['p_value']:.4f}")
    logger.info(f"   Strength: {results['correlation']['strength']}")
    
    return results


# ============================================================================
# EXAMPLE 3: TIME SERIES ANALYSIS
# ============================================================================

def example_time_series_analysis():
    """
    Example: Complete time series analysis
    """
    logger.info("=" * 80)
    logger.info("EXAMPLE 3: TIME SERIES ANALYSIS")
    logger.info("=" * 80)
    
    # Generate sample time series
    ts_data = generate_sample_time_series(n_days=365)
    
    # Initialize time series analyzer
    ts_analyzer = TimeSeriesAnalyzer(ts_data, output_dir='./outputs/timeseries')
    
    # Run comprehensive analysis
    results = ts_analyzer.comprehensive_analysis()
    
    logger.info("\nTime Series Analysis Summary:")
    
    # Print stationarity results
    if 'stationarity' in results and results['stationarity']:
        st = results['stationarity']
        logger.info(f"  ADF Test - Stationary: {st['adf_test']['is_stationary']}")
        logger.info(f"  KPSS Test - Stationary: {st['kpss_test']['is_stationary']}")
    
    # Print best ARIMA model
    arima_keys = [k for k in results.keys() if k.startswith('arima_')]
    if arima_keys:
        best_model = min(arima_keys, key=lambda k: results[k].get('aic', float('inf')))
        if best_model in results and results[best_model]:
            logger.info(f"  Best ARIMA model: {best_model}")
            logger.info(f"  AIC: {results[best_model]['aic']:.2f}")
            logger.info(f"  BIC: {results[best_model]['bic']:.2f}")
    
    return results


# ============================================================================
# EXAMPLE 4: ADVANCED VISUALIZATIONS
# ============================================================================

def example_advanced_visualizations():
    """
    Example: Create advanced visualizations
    """
    logger.info("=" * 80)
    logger.info("EXAMPLE 4: ADVANCED VISUALIZATIONS")
    logger.info("=" * 80)
    
    # Generate sample data
    data = generate_sample_clinical_data(n_samples=500)
    
    # Initialize visualizer
    viz = AdvancedVisualizer(output_dir='./outputs/visualizations')
    
    # 1. Ridgeline plot
    logger.info("\n1. Creating ridgeline plot...")
    viz.create_ridgeline_plot(
        data=data,
        category_col='diagnosis',
        value_col='MMSE',
        figsize=(12, 8)
    )
    
    # 2. Waterfall chart (example financial data)
    logger.info("\n2. Creating waterfall chart...")
    categories = ['Starting Value', 'Increase A', 'Decrease B', 
                 'Increase C', 'Decrease D']
    values = [100, 30, -20, 45, -15]
    viz.create_waterfall_chart(
        categories=categories,
        values=values,
        title='Value Changes Over Time'
    )
    
    # 3. 3D scatter plot
    logger.info("\n3. Creating 3D scatter plot...")
    viz.create_3d_scatter(
        data=data,
        x_col='age',
        y_col='MMSE',
        z_col='hippocampus_volume',
        color_col='diagnosis',
        figsize=(12, 9)
    )
    
    # 4. Radar chart
    logger.info("\n4. Creating radar chart...")
    # Normalize scores for comparison
    categories = ['MMSE', 'Abeta', 'Hippocampus', 'Education', 'BMI']
    
    ad_data = data[data['diagnosis'] == 'AD']
    mci_data = data[data['diagnosis'] == 'MCI']
    cn_data = data[data['diagnosis'] == 'CN']
    
    # Normalize to 0-1 scale
    def normalize_scores(group_data):
        return [
            group_data['MMSE'].mean() / 30,
            group_data['CSF_Abeta'].mean() / 1500,
            group_data['hippocampus_volume'].mean() / 1400,
            group_data['education_years'].mean() / 22,
            group_data['bmi'].mean() / 50
        ]
    
    radar_data = {
        'AD': normalize_scores(ad_data),
        'MCI': normalize_scores(mci_data),
        'CN': normalize_scores(cn_data)
    }
    
    viz.create_radar_chart(
        data=radar_data,
        categories=categories,
        title='Normalized Group Comparisons'
    )
    
    # 5. Parallel coordinates
    logger.info("\n5. Creating parallel coordinates plot...")
    # Select subset of features
    plot_data = data[['MMSE', 'age', 'hippocampus_volume', 
                     'CSF_Abeta', 'diagnosis']].dropna()
    plot_data = plot_data.sample(min(200, len(plot_data)))  # Sample for clarity
    
    viz.create_parallel_coordinates(
        data=plot_data,
        class_column='diagnosis',
        figsize=(14, 8)
    )
    
    logger.info("\nAll advanced visualizations created!")


# ============================================================================
# EXAMPLE 5: PUBLICATION-READY FIGURES
# ============================================================================

def example_publication_figure():
    """
    Example: Create publication-ready multi-panel figure
    """
    logger.info("=" * 80)
    logger.info("EXAMPLE 5: PUBLICATION-READY FIGURE")
    logger.info("=" * 80)
    
    # Generate data
    data = generate_sample_clinical_data(n_samples=500)
    
    # Create figure with multiple panels
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Panel A: Distribution comparison
    ax1 = fig.add_subplot(gs[0, :2])
    for diagnosis in ['AD', 'MCI', 'CN']:
        subset = data[data['diagnosis'] == diagnosis]['MMSE'].dropna()
        ax1.hist(subset, bins=20, alpha=0.5, label=diagnosis, density=True)
    ax1.set_xlabel('MMSE Score', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax1.set_title('A) MMSE Distribution by Diagnosis', 
                 fontsize=12, fontweight='bold', loc='left')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Panel B: Box plot comparison
    ax2 = fig.add_subplot(gs[0, 2])
    data.boxplot(column='hippocampus_volume', by='diagnosis', ax=ax2)
    ax2.set_xlabel('Diagnosis', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Hippocampus Volume', fontsize=11, fontweight='bold')
    ax2.set_title('B) Volume by Group', fontsize=12, fontweight='bold', loc='left')
    plt.suptitle('')  # Remove automatic title
    
    # Panel C: Correlation scatter
    ax3 = fig.add_subplot(gs[1, :2])
    colors = {'AD': 'red', 'MCI': 'orange', 'CN': 'blue'}
    for diagnosis in ['AD', 'MCI', 'CN']:
        subset = data[data['diagnosis'] == diagnosis]
        ax3.scatter(subset['age'], subset['hippocampus_volume'],
                   alpha=0.5, label=diagnosis, c=colors[diagnosis], s=30)
    ax3.set_xlabel('Age (years)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Hippocampus Volume', fontsize=11, fontweight='bold')
    ax3.set_title('C) Age vs Hippocampus Volume',
                 fontsize=12, fontweight='bold', loc='left')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Panel D: Correlation heatmap
    ax4 = fig.add_subplot(gs[1, 2])
    numeric_cols = ['age', 'MMSE', 'hippocampus_volume', 'CSF_Abeta', 'bmi']
    corr = data[numeric_cols].corr()
    im = ax4.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    ax4.set_xticks(range(len(numeric_cols)))
    ax4.set_yticks(range(len(numeric_cols)))
    ax4.set_xticklabels([c.replace('_', '\n') for c in numeric_cols], 
                        fontsize=8, rotation=45, ha='right')
    ax4.set_yticklabels([c.replace('_', '\n') for c in numeric_cols], fontsize=8)
    ax4.set_title('D) Correlation Matrix', fontsize=12, fontweight='bold', loc='left')
    plt.colorbar(im, ax=ax4)
    
    # Panel E: Violin plot
    ax5 = fig.add_subplot(gs[2, :])
    data_plot = data.melt(id_vars=['diagnosis'], 
                         value_vars=['MMSE', 'CSF_Abeta', 'hippocampus_volume'],
                         var_name='Measure', value_name='Value')
    
    # Normalize for visualization
    for measure in data_plot['Measure'].unique():
        mask = data_plot['Measure'] == measure
        vals = data_plot.loc[mask, 'Value']
        data_plot.loc[mask, 'Value'] = (vals - vals.min()) / (vals.max() - vals.min())
    
    import seaborn as sns
    sns.violinplot(data=data_plot, x='Measure', y='Value', hue='diagnosis', 
                  split=False, ax=ax5)
    ax5.set_xlabel('Biomarker (Normalized)', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Normalized Value', fontsize=11, fontweight='bold')
    ax5.set_title('E) Biomarker Profiles by Diagnosis',
                 fontsize=12, fontweight='bold', loc='left')
    
    # Save figure
    plt.savefig('./outputs/publication_figure.png', 
               dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logger.info("Publication-ready figure created!")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Run all analysis examples
    """
    logger.info("\n" + "=" * 80)
    logger.info("COMPREHENSIVE DATA ANALYSIS PIPELINE - COMPLETE EXAMPLES")
    logger.info("=" * 80 + "\n")
    
    try:
        # Example 1: Exploratory Data Analysis
        eda_results = example_exploratory_analysis()
        
        # Example 2: Statistical Analysis
        stats_results = example_statistical_analysis()
        
        # Example 3: Time Series Analysis
        ts_results = example_time_series_analysis()
        
        # Example 4: Advanced Visualizations
        example_advanced_visualizations()
        
        # Example 5: Publication Figure
        example_publication_figure()
        
        logger.info("\n" + "=" * 80)
        logger.info("ALL ANALYSES COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info("\nOutputs saved to:")
        logger.info("  - ./outputs/eda/ (Exploratory Data Analysis)")
        logger.info("  - ./outputs/statistics/ (Statistical Tests)")
        logger.info("  - ./outputs/timeseries/ (Time Series Analysis)")
        logger.info("  - ./outputs/visualizations/ (Advanced Plots)")
        logger.info("  - ./outputs/publication_figure.png")
        
    except Exception as e:
        logger.error(f"Error during execution: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
