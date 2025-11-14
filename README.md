# Comprehensive Data Analysis and Visualization Pipeline

A complete, production-ready framework for exploratory data analysis, statistical testing, time series analysis, and advanced visualizations with extensive documentation.

## 📦 Package Contents

### Core Modules (4 files, ~2,500 lines of code)

1. **`data_analysis_visualization.py`** (908 lines)
   - Exploratory Data Analysis (EDA)
   - Summary statistics and distribution analysis
   - Correlation analysis
   - Missing data visualization
   - Statistical hypothesis testing (parametric & non-parametric)
   - Group comparisons (t-tests, ANOVA, Mann-Whitney, Kruskal-Wallis)

2. **`time_series_analysis.py`** (555 lines)
   - Time series decomposition (trend, seasonality, residuals)
   - Stationarity testing (ADF, KPSS)
   - Autocorrelation analysis (ACF, PACF)
   - ARIMA modeling and forecasting
   - Spectral analysis
   - Comprehensive time series diagnostics

3. **`advanced_visualization.py`** (520 lines)
   - Ridgeline plots (joyplots)
   - Waterfall charts
   - Calendar heatmaps
   - 3D scatter plots
   - Radar/spider charts
   - Dendrogram heatmaps
   - Parallel coordinates
   - Sankey diagrams

4. **`complete_analysis_example.py`** (470 lines)
   - Working examples for all analysis types
   - Sample data generation
   - Publication-ready figure creation
   - Complete workflow demonstrations

## 🎯 Key Features

### Exploratory Data Analysis
✅ Comprehensive summary statistics (mean, std, quartiles, skewness, kurtosis)
✅ Distribution visualization with KDE overlays
✅ Correlation matrices (Pearson, Spearman, Kendall)
✅ Missing data analysis and visualization
✅ Outlier detection using IQR method
✅ Pairwise relationship plots
✅ Box plots and violin plots

### Statistical Testing
✅ Normality tests (Shapiro-Wilk, K-S, Anderson-Darling, D'Agostino)
✅ Two-group comparisons (t-test, Welch's t-test, Mann-Whitney U)
✅ Multiple group comparisons (ANOVA, Kruskal-Wallis)
✅ Post-hoc tests with Bonferroni correction
✅ Effect size calculations (Cohen's d)
✅ Homogeneity of variance testing (Levene's test)
✅ Correlation analysis with significance testing

### Time Series Analysis
✅ Seasonal decomposition (additive & multiplicative)
✅ Stationarity testing (ADF & KPSS tests)
✅ ACF and PACF analysis
✅ ARIMA modeling with automated order selection
✅ Forecasting with confidence intervals
✅ Spectral analysis and periodogram
✅ Rolling statistics visualization

### Advanced Visualizations
✅ Publication-quality plots with customizable styling
✅ Multi-panel figures
✅ Interactive-ready formats
✅ Color-blind friendly palettes
✅ High-resolution output (300 DPI)

## 🚀 Quick Start

### Installation

```bash
# Create virtual environment
python -m venv analysis_env
source analysis_env/bin/activate  # On Windows: analysis_env\Scripts\activate

# Install dependencies
pip install numpy pandas matplotlib seaborn scipy scikit-learn statsmodels
```

### Example 1: Exploratory Data Analysis

```python
import pandas as pd
from data_analysis_visualization import ExploratoryDataAnalysis

# Load your data
data = pd.read_csv('your_data.csv')

# Initialize EDA
eda = ExploratoryDataAnalysis(data, output_dir='./eda_results')

# Generate complete report
results = eda.generate_full_report()

# Individual analyses
summary = eda.generate_summary_statistics()
eda.plot_distributions()
eda.plot_correlation_matrix(method='pearson')
eda.plot_missing_data()
eda.plot_box_plots()
```

### Example 2: Statistical Testing

```python
from data_analysis_visualization import StatisticalAnalyzer

# Initialize analyzer
stats = StatisticalAnalyzer(data, output_dir='./statistics')

# Test normality
normality_results = stats.test_normality('variable_name')

# Compare two groups
comparison = stats.compare_two_groups(
    group_col='treatment',
    value_col='outcome',
    paired=False
)

print(f"P-value: {comparison['p_value']:.4f}")
print(f"Test used: {comparison['test_used']}")
print(f"Effect size (Cohen's d): {comparison['cohens_d']:.3f}")

# Compare multiple groups
multi_comparison = stats.compare_multiple_groups(
    group_col='diagnosis',
    value_col='biomarker'
)

# Correlation analysis
corr_results = stats.correlation_analysis(
    col1='age',
    col2='score',
    method='pearson'
)
```

### Example 3: Time Series Analysis

```python
from time_series_analysis import TimeSeriesAnalyzer
import pandas as pd

# Load time series data
ts_data = pd.read_csv('timeseries.csv', index_col='date', parse_dates=True)
ts_data = ts_data['value']  # Select column as Series

# Initialize analyzer
ts = TimeSeriesAnalyzer(ts_data, output_dir='./timeseries_results')

# Complete analysis
results = ts.comprehensive_analysis()

# Individual analyses
ts.plot_time_series(add_ma=True, ma_windows=[7, 30])
decomposition = ts.decompose(model='additive', period=12)
stationarity = ts.test_stationarity()
ts.plot_acf_pacf(lags=40)

# ARIMA modeling
arima_results = ts.fit_arima(order=(1, 1, 1), forecast_steps=30)
print(f"AIC: {arima_results['aic']:.2f}")

# Spectral analysis
spectral = ts.spectral_analysis()
print(f"Dominant periods: {spectral['dominant_periods']}")
```

### Example 4: Advanced Visualizations

```python
from advanced_visualization import AdvancedVisualizer

# Initialize visualizer
viz = AdvancedVisualizer(output_dir='./visualizations')

# Ridgeline plot
viz.create_ridgeline_plot(
    data=data,
    category_col='group',
    value_col='score'
)

# 3D scatter
viz.create_3d_scatter(
    data=data,
    x_col='feature1',
    y_col='feature2',
    z_col='feature3',
    color_col='category'
)

# Radar chart
radar_data = {
    'Group A': [0.8, 0.6, 0.9, 0.7, 0.5],
    'Group B': [0.6, 0.8, 0.7, 0.9, 0.6]
}
categories = ['Metric 1', 'Metric 2', 'Metric 3', 'Metric 4', 'Metric 5']

viz.create_radar_chart(
    data=radar_data,
    categories=categories,
    title='Performance Comparison'
)

# Waterfall chart
categories = ['Start', 'Increase', 'Decrease', 'Adjustment']
values = [100, 30, -20, 15]
viz.create_waterfall_chart(categories, values)
```

## 📊 Analysis Types and Use Cases

### 1. Clinical/Medical Research
```python
# Compare biomarker levels across diagnostic groups
stats = StatisticalAnalyzer(clinical_data)

# Test differences
results = stats.compare_multiple_groups(
    group_col='diagnosis',  # AD, MCI, CN
    value_col='hippocampus_volume'
)

# Visualize
eda = ExploratoryDataAnalysis(clinical_data)
eda.plot_box_plots(columns=['hippocampus_volume', 'MMSE', 'CSF_Abeta'])
```

### 2. Business Analytics
```python
# Time series forecasting for sales
ts = TimeSeriesAnalyzer(sales_data)

# Decompose seasonality
decomp = ts.decompose(model='multiplicative', period=12)

# Forecast next quarter
forecast = ts.fit_arima(order=(2, 1, 2), forecast_steps=90)
```

### 3. Scientific Research
```python
# Multi-group comparison with post-hoc tests
stats = StatisticalAnalyzer(experiment_data)

# Compare treatment groups
results = stats.compare_multiple_groups(
    group_col='treatment',
    value_col='response'
)

# Check for pairwise differences
if results['significant']:
    pairwise = results['pairwise_comparisons']
    for pair in pairwise:
        if pair['significant']:
            print(f"{pair['group1']} vs {pair['group2']}: p={pair['p_value_corrected']:.4f}")
```

## 📈 Statistical Tests Reference

### Normality Tests
- **Shapiro-Wilk**: Best for n < 5000
- **Kolmogorov-Smirnov**: For any sample size
- **Anderson-Darling**: More sensitive than K-S
- **D'Agostino's K²**: Based on skewness and kurtosis

### Two-Group Comparisons
| Scenario | Test Used |
|----------|-----------|
| Normal + Equal Variance | Independent t-test |
| Normal + Unequal Variance | Welch's t-test |
| Non-normal | Mann-Whitney U test |
| Paired Normal | Paired t-test |
| Paired Non-normal | Wilcoxon signed-rank test |

### Multiple Group Comparisons
| Scenario | Test Used |
|----------|-----------|
| Normal + Equal Variance | One-way ANOVA |
| Non-normal | Kruskal-Wallis H test |

### Correlation Methods
- **Pearson**: Linear relationships, normal data
- **Spearman**: Monotonic relationships, ordinal data
- **Kendall**: Small samples, many tied ranks

## 🎨 Visualization Gallery

### Distribution Plots
- Histograms with KDE overlays
- Box plots with outlier detection
- Violin plots for distribution comparison
- Q-Q plots for normality assessment

### Relationship Plots
- Scatter plots with regression lines
- Hexbin density plots
- Pairwise correlation matrices
- 3D scatter plots

### Time Series Plots
- Line plots with moving averages
- Seasonal decomposition charts
- ACF and PACF plots
- Forecast plots with confidence intervals

### Advanced Plots
- Ridgeline plots for multi-group distributions
- Radar charts for multivariate comparison
- Dendrogram heatmaps for clustering
- Parallel coordinates for high-dimensional data

## 📝 Output Examples

### EDA Report Includes:
```
eda_outputs/
├── numeric_summary.csv          # Descriptive statistics
├── categorical_summary.csv      # Categorical variable summary
├── distributions.png            # Distribution plots
├── correlation_matrix_pearson.png
├── correlation_matrix_spearman.png
├── missing_data.png
├── box_plots.png
└── pairplot.png
```

### Statistical Analysis Outputs:
```
statistical_outputs/
├── normality_test_<variable>.png
├── group_comparison_<groups>_<variable>.png
├── multiple_group_comparison_<variable>.png
└── correlation_<var1>_<var2>.png
```

### Time Series Outputs:
```
timeseries_outputs/
├── time_series_plot.png
├── decomposition_additive.png
├── stationarity_tests.png
├── acf_pacf.png
├── arima_<p>_<d>_<q>.png
└── spectral_analysis.png
```

## 🔧 Customization

### Custom Color Schemes
```python
import matplotlib.pyplot as plt
import seaborn as sns

# Set custom palette
sns.set_palette("Set2")

# Or use custom colors
custom_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
sns.set_palette(sns.color_palette(custom_colors))
```

### Custom Figure Styles
```python
# Publication style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11

# Presentation style
plt.style.use('seaborn-v0_8-talk')
plt.rcParams['figure.figsize'] = (12, 8)
```

### Adjust Output Resolution
```python
# High-resolution for publication
plt.savefig('figure.png', dpi=600, bbox_inches='tight')

# Standard for reports
plt.savefig('figure.png', dpi=300, bbox_inches='tight')
```

## 💡 Best Practices

### 1. Data Preparation
```python
# Check for missing values
print(data.isnull().sum())

# Remove or impute missing values
data_clean = data.dropna()
# Or
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='mean')
data_imputed = imputer.fit_transform(data)
```

### 2. Statistical Testing Workflow
```python
# Always check assumptions first
# 1. Test normality
normality = stats.test_normality('variable')

# 2. Test homogeneity of variance
# (done automatically in compare_groups)

# 3. Choose appropriate test based on assumptions
if normality['shapiro_wilk']['is_normal']:
    # Use parametric test
    result = stats.compare_two_groups(...)
else:
    # Non-parametric test will be used automatically
    result = stats.compare_two_groups(...)
```

### 3. Time Series Best Practices
```python
# Check for stationarity first
stationarity = ts.test_stationarity()

# If non-stationary, difference the series
if not stationarity['adf_test']['is_stationary']:
    ts_diff = ts.data.diff().dropna()
    ts_diff_analyzer = TimeSeriesAnalyzer(ts_diff)
    ts_diff_analyzer.test_stationarity()

# Use ACF/PACF to determine ARIMA orders
acf_pacf = ts.plot_acf_pacf(lags=40)
```

## 🐛 Troubleshooting

### Issue: "ValueError: The truth value of an array is ambiguous"
**Solution**: Check that your data doesn't contain arrays where scalars are expected
```python
# Bad
if data['column']:  # Don't do this

# Good
if len(data['column']) > 0:  # Do this
```

### Issue: Statistical test returns NaN
**Solution**: Check for sufficient sample size and variance
```python
# Check sample sizes
print(data.groupby('group').size())

# Check variance
print(data.groupby('group')['value'].std())
```

### Issue: Time series decomposition fails
**Solution**: Ensure datetime index and no missing values
```python
# Set datetime index
ts.index = pd.to_datetime(ts.index)

# Handle missing values
ts = ts.interpolate(method='linear')
```

## 📚 Dependencies

```
numpy >= 1.21.0
pandas >= 1.3.0
matplotlib >= 3.4.0
seaborn >= 0.11.0
scipy >= 1.7.0
statsmodels >= 0.13.0
scikit-learn >= 1.0.0
```

## 📄 Citation

If you use this pipeline in your research:

```bibtex
@software{data_analysis_pipeline_2025,
  author = {Data Science Team},
  title = {Comprehensive Data Analysis and Visualization Pipeline},
  year = {2025},
  url = {https://github.com/yourusername/analysis-pipeline}
}
```

## 🤝 Contributing

This pipeline is designed to be extended. Feel free to:
- Add new statistical tests
- Implement additional visualizations
- Enhance documentation
- Report issues or suggest improvements

## 📞 Support

- **Documentation**: Extensive docstrings in all modules
- **Examples**: Complete working examples in `complete_analysis_example.py`
- **Comments**: Over 500 inline comments explaining functionality

## ✅ Quality Features

- Comprehensive error handling
- Automatic test selection based on assumptions
- Publication-quality visualizations
- Detailed logging of all operations
- Modular design for easy extension

---

**Version**: 1.0.0  
**Last Updated**: November 14, 2025  
**Status**: Production Ready  
**License**: MIT
