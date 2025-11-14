# Data Analysis Pipeline - Quick Reference Guide

## 📚 Module Overview

### 1. data_analysis_visualization.py (908 lines)
**Purpose**: Exploratory data analysis and statistical testing

**Key Classes:**
- `ExploratoryDataAnalysis`: Complete EDA toolkit
- `StatisticalAnalyzer`: Hypothesis testing and comparisons

**Main Functions:**
```python
# EDA
eda = ExploratoryDataAnalysis(data, output_dir='./eda')
eda.generate_summary_statistics()       # Descriptive stats
eda.plot_distributions()                # Histograms + KDE
eda.plot_correlation_matrix()           # Correlation heatmap
eda.plot_missing_data()                 # Missing value analysis
eda.plot_box_plots()                    # Outlier detection
eda.plot_pairwise_relationships()       # Scatter matrix
eda.generate_full_report()              # Complete EDA

# Statistical Testing
stats = StatisticalAnalyzer(data, output_dir='./stats')
stats.test_normality('column')                          # Normality tests
stats.compare_two_groups('group_col', 'value_col')      # t-test / Mann-Whitney
stats.compare_multiple_groups('group_col', 'value_col') # ANOVA / Kruskal-Wallis
stats.correlation_analysis('col1', 'col2', 'pearson')   # Correlation tests
```

### 2. time_series_analysis.py (555 lines)
**Purpose**: Complete time series analysis

**Key Class:**
- `TimeSeriesAnalyzer`: Time series toolkit

**Main Functions:**
```python
ts = TimeSeriesAnalyzer(ts_data, output_dir='./timeseries')
ts.plot_time_series(add_ma=True)                    # Plot with moving averages
ts.decompose(model='additive', period=12)           # Seasonal decomposition
ts.test_stationarity()                              # ADF & KPSS tests
ts.plot_acf_pacf(lags=40)                          # Autocorrelation analysis
ts.fit_arima(order=(1,1,1), forecast_steps=30)     # ARIMA modeling
ts.spectral_analysis()                              # Frequency analysis
ts.comprehensive_analysis()                         # Complete analysis
```

### 3. advanced_visualization.py (520 lines)
**Purpose**: Publication-quality advanced plots

**Key Class:**
- `AdvancedVisualizer`: Advanced plotting toolkit

**Main Functions:**
```python
viz = AdvancedVisualizer(output_dir='./viz')
viz.create_ridgeline_plot(data, 'category', 'value')      # Distribution comparison
viz.create_waterfall_chart(categories, values)            # Cumulative changes
viz.create_sankey_diagram(source, target, values)         # Flow diagram
viz.create_heatmap_calendar(dates, values)                # Calendar heatmap
viz.create_dendrogram_heatmap(data)                       # Clustered heatmap
viz.create_3d_scatter(data, 'x', 'y', 'z', 'color')      # 3D scatter
viz.create_radar_chart(data_dict, categories)             # Spider chart
viz.create_parallel_coordinates(data, 'class_col')        # Parallel plot
```

### 4. complete_analysis_example.py (503 lines)
**Purpose**: Working examples and demonstrations

**Functions:**
- `generate_sample_clinical_data()`: Generate realistic test data
- `generate_sample_time_series()`: Generate time series data
- `example_exploratory_analysis()`: Complete EDA workflow
- `example_statistical_analysis()`: Statistical testing workflow
- `example_time_series_analysis()`: Time series workflow
- `example_advanced_visualizations()`: Visualization examples
- `example_publication_figure()`: Multi-panel publication figure

## 🎯 Common Use Cases

### Use Case 1: Compare Groups
```python
from data_analysis_visualization import StatisticalAnalyzer
import pandas as pd

data = pd.read_csv('study_data.csv')
stats = StatisticalAnalyzer(data)

# Two groups
result = stats.compare_two_groups(
    group_col='treatment',      # Control vs Treatment
    value_col='outcome_score',
    paired=False                # Independent samples
)

print(f"Test: {result['test_used']}")
print(f"P-value: {result['p_value']:.4f}")
print(f"Effect size: {result['cohens_d']:.3f}")

# Three or more groups
result = stats.compare_multiple_groups(
    group_col='diagnosis',      # AD vs MCI vs Control
    value_col='biomarker_level'
)

print(f"Test: {result['test_used']}")
print(f"P-value: {result['p_value']:.4f}")

# Check pairwise if significant
if result['significant']:
    for pair in result['pairwise_comparisons']:
        if pair['significant']:
            print(f"{pair['group1']} vs {pair['group2']}: p={pair['p_value_corrected']:.4f}")
```

### Use Case 2: Forecast Time Series
```python
from time_series_analysis import TimeSeriesAnalyzer
import pandas as pd

# Load data
ts_data = pd.read_csv('sales.csv', index_col='date', parse_dates=True)['sales']

# Analyze
ts = TimeSeriesAnalyzer(ts_data)

# Check stationarity
stationarity = ts.test_stationarity()
if not stationarity['adf_test']['is_stationary']:
    print("Series is non-stationary - differencing recommended")

# Decompose
decomp = ts.decompose(model='multiplicative', period=12)

# Find best ARIMA model
best_aic = float('inf')
best_order = None

for p in range(0, 3):
    for d in range(0, 2):
        for q in range(0, 3):
            try:
                result = ts.fit_arima(order=(p,d,q), forecast_steps=30)
                if result['aic'] < best_aic:
                    best_aic = result['aic']
                    best_order = (p,d,q)
            except:
                continue

print(f"Best ARIMA model: {best_order} with AIC={best_aic:.2f}")

# Forecast
forecast = ts.fit_arima(order=best_order, forecast_steps=90)
print(f"90-day forecast: {forecast['forecast'].head()}")
```

### Use Case 3: Exploratory Analysis
```python
from data_analysis_visualization import ExploratoryDataAnalysis

# Load data
data = pd.read_csv('dataset.csv')

# Complete EDA
eda = ExploratoryDataAnalysis(data, output_dir='./eda_results')
results = eda.generate_full_report()

# Access results
print("\nNumeric Summary:")
print(results['summary_statistics'])

print("\nCorrelation Matrix:")
print(results['correlation_pearson'])

# Individual visualizations
eda.plot_distributions(columns=['age', 'score', 'measurement'])
eda.plot_correlation_matrix(method='spearman')
eda.plot_missing_data()
```

### Use Case 4: Publication Figure
```python
from advanced_visualization import AdvancedVisualizer
import matplotlib.pyplot as plt

# Create multi-panel figure
fig = plt.figure(figsize=(16, 12))

# Panel A: Distribution comparison
ax1 = plt.subplot(2, 2, 1)
for group in ['A', 'B', 'C']:
    subset = data[data['group'] == group]['value']
    ax1.hist(subset, alpha=0.5, label=group, bins=30, density=True)
ax1.set_title('A) Distribution by Group')
ax1.legend()

# Panel B: Correlation heatmap
ax2 = plt.subplot(2, 2, 2)
corr = data[numeric_cols].corr()
im = ax2.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(im, ax=ax2)
ax2.set_title('B) Correlation Matrix')

# Panel C: Time series
ax3 = plt.subplot(2, 2, 3)
ax3.plot(ts_data.index, ts_data.values)
ax3.set_title('C) Time Series')

# Panel D: Box plots
ax4 = plt.subplot(2, 2, 4)
data.boxplot(column='value', by='group', ax=ax4)
ax4.set_title('D) Group Comparison')

plt.savefig('publication_figure.png', dpi=300, bbox_inches='tight')
```

## 🔧 Statistical Test Selection Guide

### Normality Testing
```python
# Use for any size
result = stats.test_normality('column')

# Check result
if result['shapiro_wilk']['is_normal']:
    print("Data is normally distributed")
else:
    print("Data is NOT normally distributed")
```

### Choosing the Right Test

#### Two Groups
| Data Type | Equal Variance | Test |
|-----------|---------------|------|
| Normal | Yes | Independent t-test |
| Normal | No | Welch's t-test |
| Non-normal | - | Mann-Whitney U |
| Paired Normal | - | Paired t-test |
| Paired Non-normal | - | Wilcoxon signed-rank |

**Code:**
```python
# Automatically selects appropriate test
result = stats.compare_two_groups(
    group_col='treatment',
    value_col='outcome',
    paired=False  # or True for paired
)
print(f"Test used: {result['test_used']}")
```

#### Multiple Groups (3+)
| Data Type | Equal Variance | Test |
|-----------|---------------|------|
| Normal | Yes | One-way ANOVA |
| Non-normal | - | Kruskal-Wallis H |

**Code:**
```python
# Automatically selects appropriate test
result = stats.compare_multiple_groups(
    group_col='treatment',
    value_col='outcome'
)
```

#### Correlation
| Data Type | Relationship | Test |
|-----------|-------------|------|
| Normal | Linear | Pearson |
| Ordinal | Monotonic | Spearman |
| Small n | Any | Kendall |

**Code:**
```python
result = stats.correlation_analysis(
    col1='var1',
    col2='var2',
    method='pearson'  # or 'spearman', 'kendall'
)
```

## 📊 Output File Structure

```
outputs/
├── eda/
│   ├── numeric_summary.csv
│   ├── categorical_summary.csv
│   ├── distributions.png
│   ├── correlation_matrix_pearson.png
│   ├── correlation_matrix_spearman.png
│   ├── missing_data.png
│   ├── box_plots.png
│   └── pairplot.png
│
├── statistics/
│   ├── normality_test_<variable>.png
│   ├── group_comparison_<groups>_<variable>.png
│   ├── multiple_group_comparison_<variable>.png
│   └── correlation_<var1>_<var2>_<method>.png
│
├── timeseries/
│   ├── time_series_plot.png
│   ├── decomposition_additive.png
│   ├── decomposition_multiplicative.png
│   ├── stationarity_tests.png
│   ├── acf_pacf.png
│   ├── arima_<p>_<d>_<q>.png
│   └── spectral_analysis.png
│
└── visualizations/
    ├── ridgeline_<category>_<value>.png
    ├── waterfall_chart.png
    ├── 3d_scatter_<x>_<y>_<z>.png
    ├── radar_chart.png
    ├── dendrogram_heatmap.png
    └── parallel_coordinates.png
```

## ⚡ Performance Tips

1. **Large Datasets**: Sample for visualization
```python
# Sample for pairplot
eda.plot_pairwise_relationships(sample_size=1000)
```

2. **Time Series**: Use appropriate frequency
```python
# Aggregate to monthly if daily is too granular
ts_monthly = ts_data.resample('M').mean()
```

3. **Memory**: Process in chunks for very large data
```python
# Process in chunks
for chunk in pd.read_csv('large_file.csv', chunksize=10000):
    # Analyze chunk
    pass
```

## 🐛 Common Issues

**Issue**: "LinAlgError: SVD did not converge"
**Solution**: Check for constant columns or perfect collinearity

**Issue**: "ValueError: x and y must have same first dimension"
**Solution**: Remove NaN values before plotting

**Issue**: Time series decomposition fails
**Solution**: Ensure no missing values and sufficient data points

## 📱 Contact & Support

- **Full Documentation**: See README.md
- **Examples**: See complete_analysis_example.py
- **Inline Help**: All functions have detailed docstrings

---

**Quick Start**: Run `python complete_analysis_example.py` to see all features in action!
