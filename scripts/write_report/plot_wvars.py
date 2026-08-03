"""
plot_wvars.py

Plot US3D wall variable data from wvars.dat (Tecplot ASCII BLOCK format).

Returns matplotlib figure objects instead of calling plt.show().
This allows integration into report generation pipelines.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt

from constants import get_ylabel


def _stacked_subplots(
    pairs: List[Tuple[str, str]],
    x: np.ndarray,
    data: Dict[str, np.ndarray],
) -> Optional[plt.Figure]:
    """
    Create vertically stacked subplots sharing the x-axis.
    
    Args:
        pairs: List of (varname, matplotlib_color_string) tuples
        x: x-coordinate array for plotting
        data: Dict of {varname: data_array}
        
    Returns:
        Matplotlib figure object, or None if no data available
    """
    # Filter to only variables that exist in data
    available = [(name, col) for name, col in pairs if name in data]
    if not available:
        return None
    
    n = len(available)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.0 * n), sharex=True)
    if n == 1:
        axes = [axes]
    
    for ax, (name, col) in zip(axes, available):
        ax.plot(x, data[name], color=col, lw=1.5)
        ax.set_ylabel(get_ylabel(name))
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('x  (m)')
    fig.subplots_adjust(hspace=0.25, wspace=0.25)
    plt.tight_layout()
    
    return fig


def plot_wall_variables(data: Dict[str, np.ndarray]) -> Dict[str, plt.Figure]:
    """
    Generate all diagnostic figures from wall variable data.
    
    Args:
        data: Dict of {varname: np.array} where 'x_cell' is x-coordinates
              All arrays should be sorted by x_cell
    
    Returns:
        Dict of {plot_name: matplotlib_figure} for all generated plots
    """
    if 'x_cell' not in data:
        raise ValueError('x_cell not in data dict')
    
    x = data['x_cell']
    figures = {}
    
    # ── Figure 1: Wall Variables in 2x2 Grid ──────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(12, 4), sharex=True)
    axes = axes.flatten()
    
    plot_configs = [
        ('p', 'tab:blue', 0),      # Top-left
        ('t', 'tab:red', 1),       # Top-right
        ('qw', 'tab:green', 2),    # Bottom-left
        ('tauw', 'tab:purple', 3)  # Bottom-right
    ]
    
    for varname, color, ax_idx in plot_configs:
        if varname in data:
            axes[ax_idx].plot(x, data[varname], color=color, lw=1.5)
            axes[ax_idx].set_ylabel(get_ylabel(varname))
            axes[ax_idx].grid(True, alpha=0.3)
    
    # Set x-labels on bottom row only
    axes[2].set_xlabel('x  (m)')
    axes[3].set_xlabel('x  (m)')
    
    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    plt.tight_layout()
    figures['wall_variables'] = fig
    
    # ── Figure 2: y+ Distribution ─────────────────────────────────────────────
    if 'yplus' in data:
        fig, ax = plt.subplots(figsize=(10, 2))
        ax.plot(x, data['yplus'], color='tab:orange', lw=1.5)
        ax.axhline(1.0, color='red', ls='--', lw=1.0,
                   label='y_plus = 1  (RANS target)')
        ax.set_xlabel('x  (m)')
        ax.set_ylabel(get_ylabel('yplus'))
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.subplots_adjust(hspace=0.25, wspace=0.25)
        plt.tight_layout()
        figures['yplus'] = fig


    # ── Figure 3: Boundary Layer Node Count ────────────────────────────────────
    if 'bl_node_counts' in data:
        fig, ax = plt.subplots(figsize=(10, 2))
        ax.plot(x, data['bl_node_counts'], color='tab:brown', lw=1.5, marker='o', markersize=3)
        ax.set_xlabel('x  (m)')
        ax.set_ylabel(get_ylabel('bl_node_counts'))
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        fig.subplots_adjust(hspace=0.25, wspace=0.25)
        plt.tight_layout()
        figures['bl_node_counts'] = fig
    
    # ── Figure 4: Boundary Layer Thicknesses ───────────────────────────────────
    fig4 = _stacked_subplots(
        [('delta', 'tab:blue'),
         ('disp', 'tab:orange'),
         ('momt', 'tab:green')],
        x, data
    )
    if fig4:
        figures['bl_thicknesses'] = fig4
    
    return figures


def compute_wall_statistics(data: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """
    Compute summary statistics for wall variables.
    
    Args:
        data: Dict of {varname: np.array}
        
    Returns:
        Dict of {varname: {'min': float, 'max': float, 'mean': float, 'max_location': float}}
    """
    stats = {}
    x = data.get('x_cell')
    
    # Skip x_cell itself
    skip_keys = {'x_cell', 'x', 'y', 'z'}
    
    for varname, array in data.items():
        if varname in skip_keys or not isinstance(array, np.ndarray):
            continue
        
        min_val = float(np.min(array))
        max_val = float(np.max(array))
        mean_val = float(np.mean(array))
        
        # Find location of maximum value
        max_idx = np.argmax(array)
        max_location = float(x[max_idx]) if x is not None else None
        
        stats[varname] = {
            'min': min_val,
            'max': max_val,
            'mean': mean_val,
            'max_location': max_location,
        }
    
    return stats