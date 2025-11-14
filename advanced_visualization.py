"""
Advanced Visualization Module
==============================

Comprehensive visualization toolkit including:
- Publication-quality plots
- Interactive visualizations
- Statistical plots
- Multi-dimensional visualizations
- Geospatial plots
- Custom color schemes

Author: Data Science Team
Date: November 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import cm
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import gaussian_kde
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


# ============================================================================
# ADVANCED VISUALIZATION CLASS
# ============================================================================

class AdvancedVisualizer:
    """
    Advanced visualization toolkit for creating publication-quality plots
    """
    
    def __init__(self, output_dir: str = './visualizations'):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save outputs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set publication-quality defaults
        plt.rcParams['figure.dpi'] = 300
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
        plt.rcParams['legend.fontsize'] = 10
        
        logger.info("Initialized Advanced Visualizer")
    
    def create_ridgeline_plot(self, data: pd.DataFrame, 
                              category_col: str,
                              value_col: str,
                              figsize: Tuple[int, int] = (12, 8),
                              overlap: float = 0.5) -> None:
        """
        Create ridgeline (joyplot) for comparing distributions
        
        Args:
            data: Input DataFrame
            category_col: Column with categories
            value_col: Column with values
            figsize: Figure size
            overlap: Overlap between ridges (0-1)
        """
        logger.info("Creating ridgeline plot...")
        
        # Get unique categories
        categories = sorted(data[category_col].unique())
        n_categories = len(categories)
        
        # Create figure
        fig, axes = plt.subplots(n_categories, 1, figsize=figsize, sharex=True)
        if n_categories == 1:
            axes = [axes]
        
        # Color palette
        colors = sns.color_palette("husl", n_categories)
        
        # Plot each category
        for idx, (cat, ax, color) in enumerate(zip(categories, axes, colors)):
            # Get data for this category
            cat_data = data[data[category_col] == cat][value_col].dropna()
            
            if len(cat_data) == 0:
                continue
            
            # Create density plot
            cat_data.plot.kde(ax=ax, color=color, linewidth=2)
            
            # Fill under curve
            x = np.linspace(cat_data.min(), cat_data.max(), 1000)
            kde = gaussian_kde(cat_data)
            y = kde(x)
            ax.fill_between(x, 0, y, alpha=0.7, color=color)
            
            # Styling
            ax.set_ylabel(str(cat), rotation=0, labelpad=50, 
                         fontsize=10, fontweight='bold')
            ax.set_ylim(0, None)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.set_yticks([])
            
            # Only show x-axis for bottom plot
            if idx < n_categories - 1:
                ax.spines['bottom'].set_visible(False)
                ax.set_xticks([])
        
        # Add x-label to bottom plot
        axes[-1].set_xlabel(value_col, fontsize=12, fontweight='bold')
        
        plt.suptitle(f'Distribution Comparison: {value_col} by {category_col}',
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(self.output_dir / f'ridgeline_{category_col}_{value_col}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Ridgeline plot saved")
    
    def create_waterfall_chart(self, categories: List[str], 
                               values: List[float],
                               title: str = "Waterfall Chart",
                               figsize: Tuple[int, int] = (12, 6)) -> None:
        """
        Create waterfall chart showing cumulative effect of values
        
        Args:
            categories: List of category names
            values: List of values (positive or negative)
            title: Chart title
            figsize: Figure size
        """
        logger.info("Creating waterfall chart...")
        
        # Calculate cumulative values
        cumulative = [0]
        for val in values:
            cumulative.append(cumulative[-1] + val)
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot bars
        for i, (cat, val) in enumerate(zip(categories, values)):
            # Determine color based on positive/negative
            color = 'green' if val >= 0 else 'red'
            
            # Plot bar from previous cumulative to current
            ax.bar(i, val, bottom=cumulative[i], color=color, alpha=0.7, 
                  edgecolor='black', linewidth=1.5)
            
            # Add value label
            y_pos = cumulative[i] + val / 2
            ax.text(i, y_pos, f'{val:+.1f}', ha='center', va='center',
                   fontweight='bold', fontsize=9)
        
        # Plot connecting lines
        for i in range(len(categories)):
            ax.plot([i, i+1], [cumulative[i+1], cumulative[i+1]], 
                   'k--', linewidth=1, alpha=0.5)
        
        # Add total bar
        total = cumulative[-1]
        ax.bar(len(categories), total, color='blue', alpha=0.7,
              edgecolor='black', linewidth=2, label=f'Total: {total:.1f}')
        
        # Styling
        ax.set_xticks(range(len(categories) + 1))
        ax.set_xticklabels(categories + ['Total'], rotation=45, ha='right')
        ax.set_ylabel('Value', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(loc='best')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'waterfall_chart.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Waterfall chart saved")
    
    def create_sankey_diagram(self, source: List[str], target: List[str],
                             values: List[float],
                             title: str = "Flow Diagram") -> None:
        """
        Create Sankey diagram for flow visualization
        Note: This creates a simplified alluvial diagram
        
        Args:
            source: List of source nodes
            target: List of target nodes
            values: List of flow values
            title: Diagram title
        """
        logger.info("Creating Sankey-style flow diagram...")
        
        # This is a simplified version - for full Sankey, use plotly
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Get unique nodes
        all_nodes = list(set(source + target))
        node_dict = {node: idx for idx, node in enumerate(all_nodes)}
        
        # Create positions
        n_nodes = len(all_nodes)
        source_nodes = list(set(source))
        target_nodes = list(set(target))
        
        # Position sources on left, targets on right
        positions = {}
        for i, node in enumerate(source_nodes):
            positions[node] = (0, i / max(1, len(source_nodes) - 1))
        for i, node in enumerate(target_nodes):
            if node not in positions:
                positions[node] = (1, i / max(1, len(target_nodes) - 1))
        
        # Plot flows
        colors = plt.cm.Set3(np.linspace(0, 1, len(values)))
        
        for s, t, v, color in zip(source, target, values, colors):
            x1, y1 = positions[s]
            x2, y2 = positions[t]
            
            # Draw flow line with varying thickness
            ax.plot([x1, x2], [y1, y2], linewidth=v/10, 
                   alpha=0.6, color=color)
            
            # Add flow label
            mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mid_x, mid_y, f'{v:.0f}', fontsize=8,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        # Plot nodes
        for node, (x, y) in positions.items():
            ax.scatter(x, y, s=500, color='lightblue', 
                      edgecolors='black', linewidth=2, zorder=5)
            ax.text(x, y, node, ha='center', va='center',
                   fontweight='bold', fontsize=10)
        
        ax.set_xlim(-0.1, 1.1)
        ax.set_ylim(-0.1, 1.1)
        ax.axis('off')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'flow_diagram.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Flow diagram saved")
    
    def create_heatmap_calendar(self, dates: pd.DatetimeIndex,
                                values: np.ndarray,
                                title: str = "Calendar Heatmap",
                                figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Create calendar heatmap (similar to GitHub contributions)
        
        Args:
            dates: DatetimeIndex with dates
            values: Array of values corresponding to dates
            title: Chart title
            figsize: Figure size
        """
        logger.info("Creating calendar heatmap...")
        
        # Create DataFrame
        df = pd.DataFrame({'date': dates, 'value': values})
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['weekday'] = df['date'].dt.weekday
        df['week'] = df['date'].dt.isocalendar().week
        
        # Get unique years
        years = sorted(df['year'].unique())
        
        # Create figure with subplots for each year
        n_years = len(years)
        fig, axes = plt.subplots(n_years, 1, figsize=figsize)
        if n_years == 1:
            axes = [axes]
        
        for year, ax in zip(years, axes):
            # Filter data for this year
            year_data = df[df['year'] == year]
            
            # Create pivot table
            pivot = year_data.pivot_table(
                index='weekday', 
                columns='week',
                values='value',
                aggfunc='mean'
            )
            
            # Plot heatmap
            sns.heatmap(pivot, ax=ax, cmap='YlOrRd', 
                       cbar_kws={'label': 'Value'},
                       linewidths=1, linecolor='white',
                       square=True)
            
            ax.set_title(f'{year}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Day of Week')
            ax.set_yticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
            ax.set_xlabel('Week')
        
        plt.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'calendar_heatmap.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Calendar heatmap saved")
    
    def create_dendrogram_heatmap(self, data: pd.DataFrame,
                                  figsize: Tuple[int, int] = (12, 10),
                                  method: str = 'ward') -> None:
        """
        Create clustered heatmap with dendrograms
        
        Args:
            data: Input DataFrame (samples x features)
            figsize: Figure size
            method: Linkage method for clustering
        """
        logger.info("Creating dendrogram heatmap...")
        
        # Standardize data
        data_std = (data - data.mean()) / data.std()
        
        # Create clustermap
        g = sns.clustermap(data_std, method=method, cmap='RdBu_r',
                          figsize=figsize, center=0,
                          linewidths=0.5, linecolor='white',
                          cbar_kws={'label': 'Standardized Value'})
        
        g.fig.suptitle('Hierarchical Clustering Heatmap',
                      fontsize=14, fontweight='bold', y=0.98)
        
        plt.savefig(self.output_dir / 'dendrogram_heatmap.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Dendrogram heatmap saved")
    
    def create_3d_scatter(self, data: pd.DataFrame,
                         x_col: str, y_col: str, z_col: str,
                         color_col: Optional[str] = None,
                         figsize: Tuple[int, int] = (12, 9)) -> None:
        """
        Create 3D scatter plot
        
        Args:
            data: Input DataFrame
            x_col: Column for x-axis
            y_col: Column for y-axis
            z_col: Column for z-axis
            color_col: Optional column for coloring points
            figsize: Figure size
        """
        logger.info("Creating 3D scatter plot...")
        
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        # Prepare data
        x = data[x_col]
        y = data[y_col]
        z = data[z_col]
        
        # Color mapping
        if color_col:
            if pd.api.types.is_numeric_dtype(data[color_col]):
                # Continuous coloring
                colors = data[color_col]
                scatter = ax.scatter(x, y, z, c=colors, cmap='viridis',
                                   s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
                plt.colorbar(scatter, ax=ax, label=color_col, pad=0.1)
            else:
                # Categorical coloring
                categories = data[color_col].unique()
                colors = plt.cm.Set1(np.linspace(0, 1, len(categories)))
                
                for cat, color in zip(categories, colors):
                    mask = data[color_col] == cat
                    ax.scatter(x[mask], y[mask], z[mask],
                             label=str(cat), c=[color], s=50,
                             alpha=0.6, edgecolors='black', linewidth=0.5)
                ax.legend(loc='best', title=color_col)
        else:
            ax.scatter(x, y, z, c='blue', s=50, alpha=0.6,
                      edgecolors='black', linewidth=0.5)
        
        # Labels
        ax.set_xlabel(x_col, fontsize=12, fontweight='bold')
        ax.set_ylabel(y_col, fontsize=12, fontweight='bold')
        ax.set_zlabel(z_col, fontsize=12, fontweight='bold')
        ax.set_title('3D Scatter Plot', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'3d_scatter_{x_col}_{y_col}_{z_col}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("3D scatter plot saved")
    
    def create_radar_chart(self, data: Dict[str, List[float]],
                          categories: List[str],
                          title: str = "Radar Chart",
                          figsize: Tuple[int, int] = (10, 10)) -> None:
        """
        Create radar (spider) chart for multivariate comparison
        
        Args:
            data: Dictionary with series_name: values
            categories: List of category names for each axis
            title: Chart title
            figsize: Figure size
        """
        logger.info("Creating radar chart...")
        
        # Number of variables
        N = len(categories)
        
        # Compute angle for each axis
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        # Create plot
        fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection='polar'))
        
        # Colors
        colors = plt.cm.Set2(np.linspace(0, 1, len(data)))
        
        # Plot each series
        for (name, values), color in zip(data.items(), colors):
            values = list(values)
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, 
                   label=name, color=color)
            ax.fill(angles, values, alpha=0.25, color=color)
        
        # Fix axis to go in the right order and start at 12 o'clock
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        
        # Draw axis lines for each angle and label
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11)
        
        # Set y-axis limits
        ax.set_ylim(0, 1)
        
        # Add legend and title
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'radar_chart.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Radar chart saved")
    
    def create_parallel_coordinates(self, data: pd.DataFrame,
                                   class_column: str,
                                   figsize: Tuple[int, int] = (14, 8)) -> None:
        """
        Create parallel coordinates plot
        
        Args:
            data: Input DataFrame
            class_column: Column name for coloring
            figsize: Figure size
        """
        logger.info("Creating parallel coordinates plot...")
        
        from pandas.plotting import parallel_coordinates
        
        fig, ax = plt.subplots(figsize=figsize)
        
        parallel_coordinates(data, class_column, ax=ax, 
                           colormap='viridis', alpha=0.5)
        
        ax.set_title('Parallel Coordinates Plot', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='best', title=class_column)
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'parallel_coordinates.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Parallel coordinates plot saved")


if __name__ == "__main__":
    logger.info("Advanced Visualization Module Ready")
