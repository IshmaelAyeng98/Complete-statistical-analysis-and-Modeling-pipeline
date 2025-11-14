"""
Time Series Analysis Module
============================

Comprehensive time series analysis including:
- Trend and seasonality decomposition
- Stationarity testing
- Autocorrelation analysis
- ARIMA modeling
- Forecasting
- Spectral analysis

Author: Data Science Team
Date: November 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, signal
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


# ============================================================================
# TIME SERIES ANALYSIS
# ============================================================================

class TimeSeriesAnalyzer:
    """
    Comprehensive time series analysis toolkit
    """
    
    def __init__(self, data: pd.Series, datetime_index: Optional[pd.DatetimeIndex] = None,
                 output_dir: str = './timeseries_outputs'):
        """
        Initialize time series analyzer
        
        Args:
            data: Time series data as pandas Series
            datetime_index: Optional datetime index (if data doesn't have one)
            output_dir: Directory to save outputs
        """
        if datetime_index is not None:
            data.index = datetime_index
        
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data must have a DatetimeIndex")
        
        self.data = data.copy()
        self.data = self.data.sort_index()  # Ensure chronological order
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized Time Series Analyzer with {len(data)} observations")
        logger.info(f"Date range: {self.data.index.min()} to {self.data.index.max()}")
    
    def plot_time_series(self, figsize: Tuple[int, int] = (14, 6),
                        add_ma: bool = True, ma_windows: List[int] = [7, 30]) -> None:
        """
        Plot time series with optional moving averages
        
        Args:
            figsize: Figure size
            add_ma: Whether to add moving averages
            ma_windows: Windows for moving averages (in days)
        """
        logger.info("Plotting time series...")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot original series
        ax.plot(self.data.index, self.data.values, 
               label='Original', color='blue', linewidth=1.5, alpha=0.7)
        
        # Add moving averages
        if add_ma:
            colors = ['orange', 'red', 'green', 'purple']
            for i, window in enumerate(ma_windows):
                ma = self.data.rolling(window=window, center=True).mean()
                ax.plot(ma.index, ma.values, 
                       label=f'{window}-period MA', 
                       color=colors[i % len(colors)],
                       linewidth=2, linestyle='--')
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title(f'Time Series Plot: {self.data.name or "Data"}', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'time_series_plot.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Time series plot saved")
    
    def decompose(self, model: str = 'additive', period: Optional[int] = None,
                 figsize: Tuple[int, int] = (14, 10)) -> Dict[str, pd.Series]:
        """
        Decompose time series into trend, seasonal, and residual components
        
        Args:
            model: 'additive' or 'multiplicative'
            period: Seasonal period (None = infer from data)
            figsize: Figure size
            
        Returns:
            Dictionary with decomposition components
        """
        logger.info(f"Decomposing time series ({model} model)...")
        
        # Infer period if not provided
        if period is None:
            # Try to infer from frequency
            freq = pd.infer_freq(self.data.index)
            if freq:
                if 'D' in freq or 'B' in freq:  # Daily or Business daily
                    period = 7  # Weekly seasonality
                elif 'W' in freq:  # Weekly
                    period = 4  # Monthly seasonality
                elif 'M' in freq or 'MS' in freq:  # Monthly
                    period = 12  # Yearly seasonality
                elif 'H' in freq:  # Hourly
                    period = 24  # Daily seasonality
                else:
                    period = 12  # Default
            else:
                period = 12  # Default
            
            logger.info(f"Inferred period: {period}")
        
        # Perform decomposition
        try:
            decomposition = seasonal_decompose(
                self.data.dropna(),
                model=model,
                period=period,
                extrapolate_trend='freq'
            )
            
            # Extract components
            trend = decomposition.trend
            seasonal = decomposition.seasonal
            residual = decomposition.resid
            
            # Create comprehensive plot
            fig, axes = plt.subplots(4, 1, figsize=figsize)
            
            # Original series
            axes[0].plot(self.data.index, self.data.values, color='blue', linewidth=1.5)
            axes[0].set_ylabel('Original', fontsize=10)
            axes[0].set_title(f'Time Series Decomposition ({model.capitalize()} Model)',
                            fontsize=14, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            # Trend
            axes[1].plot(trend.index, trend.values, color='red', linewidth=2)
            axes[1].set_ylabel('Trend', fontsize=10)
            axes[1].grid(True, alpha=0.3)
            
            # Seasonal
            axes[2].plot(seasonal.index, seasonal.values, color='green', linewidth=1.5)
            axes[2].set_ylabel('Seasonal', fontsize=10)
            axes[2].grid(True, alpha=0.3)
            
            # Residual
            axes[3].plot(residual.index, residual.values, color='orange', linewidth=1)
            axes[3].axhline(y=0, color='black', linestyle='--', linewidth=1)
            axes[3].set_ylabel('Residual', fontsize=10)
            axes[3].set_xlabel('Date', fontsize=10)
            axes[3].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.output_dir / f'decomposition_{model}.png',
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            results = {
                'trend': trend,
                'seasonal': seasonal,
                'residual': residual,
                'model': model,
                'period': period
            }
            
            logger.info("Time series decomposition completed")
            
            return results
            
        except Exception as e:
            logger.error(f"Decomposition failed: {e}")
            return {}
    
    def test_stationarity(self, alpha: float = 0.05) -> Dict[str, Any]:
        """
        Test if time series is stationary using multiple tests
        
        Args:
            alpha: Significance level
            
        Returns:
            Dictionary with test results
        """
        logger.info("Testing stationarity...")
        
        data_clean = self.data.dropna()
        results = {}
        
        # 1. Augmented Dickey-Fuller test
        adf_result = adfuller(data_clean, autolag='AIC')
        results['adf_test'] = {
            'test_statistic': adf_result[0],
            'p_value': adf_result[1],
            'critical_values': adf_result[4],
            'is_stationary': adf_result[1] < alpha
        }
        
        # 2. KPSS test
        kpss_result = kpss(data_clean, regression='c', nlags='auto')
        results['kpss_test'] = {
            'test_statistic': kpss_result[0],
            'p_value': kpss_result[1],
            'critical_values': kpss_result[3],
            'is_stationary': kpss_result[1] > alpha  # Note: reversed for KPSS
        }
        
        # 3. Rolling statistics
        rolling_mean = data_clean.rolling(window=12).mean()
        rolling_std = data_clean.rolling(window=12).std()
        
        # Visualization
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        # Plot 1: Time series with rolling statistics
        ax = axes[0]
        ax.plot(data_clean.index, data_clean.values, 
               label='Original', color='blue', linewidth=1.5)
        ax.plot(rolling_mean.index, rolling_mean.values,
               label='Rolling Mean', color='red', linewidth=2)
        ax.plot(rolling_std.index, rolling_std.values,
               label='Rolling Std', color='green', linewidth=2)
        ax.set_title('Stationarity Assessment: Rolling Statistics',
                    fontsize=12, fontweight='bold')
        ax.set_ylabel('Value')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        # Plot 2: First differences
        ax = axes[1]
        diff = data_clean.diff().dropna()
        ax.plot(diff.index, diff.values, color='purple', linewidth=1.5)
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax.set_title('First Differences', fontsize=12, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Differenced Value')
        ax.grid(True, alpha=0.3)
        
        # Add test results as text
        adf_text = f"ADF Test: p-value = {results['adf_test']['p_value']:.4f}"
        adf_text += f" ({'Stationary' if results['adf_test']['is_stationary'] else 'Non-stationary'})"
        kpss_text = f"KPSS Test: p-value = {results['kpss_test']['p_value']:.4f}"
        kpss_text += f" ({'Stationary' if results['kpss_test']['is_stationary'] else 'Non-stationary'})"
        
        fig.text(0.5, 0.02, f"{adf_text}\n{kpss_text}",
                ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat'))
        
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.1)
        plt.savefig(self.output_dir / 'stationarity_tests.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Stationarity tests completed")
        logger.info(f"  ADF test: {'Stationary' if results['adf_test']['is_stationary'] else 'Non-stationary'}")
        logger.info(f"  KPSS test: {'Stationary' if results['kpss_test']['is_stationary'] else 'Non-stationary'}")
        
        return results
    
    def plot_acf_pacf(self, lags: int = 40, figsize: Tuple[int, int] = (14, 8)) -> Dict[str, Any]:
        """
        Plot autocorrelation and partial autocorrelation functions
        
        Args:
            lags: Number of lags to plot
            figsize: Figure size
            
        Returns:
            Dictionary with ACF and PACF values
        """
        logger.info("Computing ACF and PACF...")
        
        data_clean = self.data.dropna()
        
        # Calculate ACF and PACF
        acf_values = acf(data_clean, nlags=lags)
        pacf_values = pacf(data_clean, nlags=lags)
        
        # Create plots
        fig, axes = plt.subplots(2, 1, figsize=figsize)
        
        # ACF plot
        plot_acf(data_clean, lags=lags, ax=axes[0], alpha=0.05)
        axes[0].set_title('Autocorrelation Function (ACF)', 
                         fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # PACF plot
        plot_pacf(data_clean, lags=lags, ax=axes[1], alpha=0.05, method='ywm')
        axes[1].set_title('Partial Autocorrelation Function (PACF)',
                         fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'acf_pacf.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("ACF and PACF plots saved")
        
        return {
            'acf': acf_values,
            'pacf': pacf_values
        }
    
    def fit_arima(self, order: Tuple[int, int, int] = (1, 1, 1),
                 forecast_steps: int = 30) -> Dict[str, Any]:
        """
        Fit ARIMA model and generate forecasts
        
        Args:
            order: ARIMA order (p, d, q)
            forecast_steps: Number of steps to forecast
            
        Returns:
            Dictionary with model results and forecasts
        """
        logger.info(f"Fitting ARIMA{order} model...")
        
        data_clean = self.data.dropna()
        
        try:
            # Fit model
            model = ARIMA(data_clean, order=order)
            fitted_model = model.fit()
            
            # Get fitted values and residuals
            fitted_values = fitted_model.fittedvalues
            residuals = fitted_model.resid
            
            # Generate forecasts
            forecast_result = fitted_model.forecast(steps=forecast_steps)
            
            # Create forecast index
            last_date = data_clean.index[-1]
            freq = pd.infer_freq(data_clean.index) or 'D'
            forecast_index = pd.date_range(start=last_date, periods=forecast_steps + 1, 
                                          freq=freq)[1:]
            
            # Visualization
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Plot 1: Fitted vs Actual
            ax = axes[0, 0]
            ax.plot(data_clean.index, data_clean.values, 
                   label='Actual', color='blue', linewidth=1.5)
            ax.plot(fitted_values.index, fitted_values.values,
                   label='Fitted', color='red', linewidth=1.5, alpha=0.7)
            ax.set_title('Actual vs Fitted Values', fontsize=12, fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Plot 2: Forecast
            ax = axes[0, 1]
            # Plot historical data (last 100 points)
            plot_start = max(0, len(data_clean) - 100)
            ax.plot(data_clean.index[plot_start:], data_clean.values[plot_start:],
                   label='Historical', color='blue', linewidth=1.5)
            # Plot forecast
            ax.plot(forecast_index, forecast_result,
                   label='Forecast', color='red', linewidth=2, linestyle='--')
            ax.set_title(f'{forecast_steps}-Step Forecast', fontsize=12, fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Plot 3: Residuals
            ax = axes[1, 0]
            ax.plot(residuals.index, residuals.values, color='purple', linewidth=1)
            ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
            ax.set_title('Residuals', fontsize=12, fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel('Residual')
            ax.grid(True, alpha=0.3)
            
            # Plot 4: Residuals histogram
            ax = axes[1, 1]
            ax.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
            ax.set_title('Residuals Distribution', fontsize=12, fontweight='bold')
            ax.set_xlabel('Residual')
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)
            
            plt.suptitle(f'ARIMA{order} Model Analysis', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(self.output_dir / f'arima_{order[0]}_{order[1]}_{order[2]}.png',
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # Model diagnostics
            results = {
                'order': order,
                'aic': fitted_model.aic,
                'bic': fitted_model.bic,
                'fitted_values': fitted_values,
                'residuals': residuals,
                'forecast': pd.Series(forecast_result, index=forecast_index),
                'model_summary': str(fitted_model.summary())
            }
            
            logger.info(f"ARIMA model fitted successfully")
            logger.info(f"  AIC: {fitted_model.aic:.2f}")
            logger.info(f"  BIC: {fitted_model.bic:.2f}")
            
            return results
            
        except Exception as e:
            logger.error(f"ARIMA fitting failed: {e}")
            return {}
    
    def spectral_analysis(self, figsize: Tuple[int, int] = (14, 8)) -> Dict[str, Any]:
        """
        Perform spectral analysis to identify dominant frequencies
        
        Args:
            figsize: Figure size
            
        Returns:
            Dictionary with spectral analysis results
        """
        logger.info("Performing spectral analysis...")
        
        data_clean = self.data.dropna().values
        
        # Compute power spectral density using Welch's method
        frequencies, psd = welch(data_clean, fs=1.0, nperseg=min(256, len(data_clean)//4))
        
        # Find dominant frequencies
        dominant_indices = np.argsort(psd)[-5:][::-1]  # Top 5 frequencies
        dominant_freqs = frequencies[dominant_indices]
        dominant_powers = psd[dominant_indices]
        
        # Compute periodogram
        freq_periodogram, psd_periodogram = periodogram(data_clean, fs=1.0)
        
        # Visualization
        fig, axes = plt.subplots(2, 1, figsize=figsize)
        
        # Plot 1: Power Spectral Density (Welch)
        ax = axes[0]
        ax.semilogy(frequencies, psd, color='blue', linewidth=1.5)
        ax.scatter(dominant_freqs, dominant_powers, color='red', s=100, 
                  zorder=5, label='Dominant Frequencies')
        ax.set_title('Power Spectral Density (Welch Method)',
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Frequency')
        ax.set_ylabel('Power Spectral Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Periodogram
        ax = axes[1]
        ax.semilogy(freq_periodogram, psd_periodogram, color='green', linewidth=1.5)
        ax.set_title('Periodogram', fontsize=12, fontweight='bold')
        ax.set_xlabel('Frequency')
        ax.set_ylabel('Power Spectral Density')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'spectral_analysis.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        results = {
            'frequencies': frequencies,
            'psd': psd,
            'dominant_frequencies': dominant_freqs,
            'dominant_powers': dominant_powers,
            'dominant_periods': 1.0 / dominant_freqs  # Convert to periods
        }
        
        logger.info("Spectral analysis completed")
        logger.info(f"Dominant periods: {results['dominant_periods']}")
        
        return results
    
    def comprehensive_analysis(self) -> Dict[str, Any]:
        """
        Run complete time series analysis pipeline
        
        Returns:
            Dictionary with all analysis results
        """
        logger.info("=" * 80)
        logger.info("RUNNING COMPREHENSIVE TIME SERIES ANALYSIS")
        logger.info("=" * 80)
        
        results = {}
        
        # 1. Basic time series plot
        self.plot_time_series()
        
        # 2. Decomposition
        results['decomposition_additive'] = self.decompose(model='additive')
        results['decomposition_multiplicative'] = self.decompose(model='multiplicative')
        
        # 3. Stationarity tests
        results['stationarity'] = self.test_stationarity()
        
        # 4. ACF and PACF
        results['acf_pacf'] = self.plot_acf_pacf()
        
        # 5. ARIMA modeling (try a few configurations)
        for order in [(1, 1, 1), (2, 1, 2), (1, 1, 2)]:
            key = f'arima_{order[0]}_{order[1]}_{order[2]}'
            results[key] = self.fit_arima(order=order)
        
        # 6. Spectral analysis
        results['spectral'] = self.spectral_analysis()
        
        logger.info("=" * 80)
        logger.info("TIME SERIES ANALYSIS COMPLETE")
        logger.info(f"All outputs saved to {self.output_dir}")
        logger.info("=" * 80)
        
        return results


if __name__ == "__main__":
    logger.info("Time Series Analysis Module Ready")
