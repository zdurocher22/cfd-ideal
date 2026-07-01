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
    title: str,
) -> Optional[plt.Figure]:
    """
    Create vertically stacked subplots sharing the x-axis.
    
    Args:
        pairs: List of (varname, matplotlib_color_string) tuples
        x: x-coordinate array for plotting
        data: Dict of {varname: data_array}
        title: Figure title
        
    Returns:
        Matplotlib figure object, or None if no data available
    """
    # Filter to only variables that exist in data
    available = [(name, col) for name, col in pairs if name in data]
    if not available:
        return None
    
    n = len(available)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3.8 * n), sharex=True)
    if n == 1:
        axes = [axes]
    
    for ax, (name, col) in zip(axes, available):
        ax.plot(x, data[name], color=col, lw=1.5)
        ax.set_ylabel(get_ylabel(name))
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('x  (m)')
    fig.suptitle(title, fontsize=12, fontweight='bold')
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
    
    # ── Figure 1: Pressure & Temperature ──────────────────────────────────────
    fig1 = _stacked_subplots(
        [('p', 'tab:blue'), ('t', 'tab:red')],
        x, data,
        'Wall Pressure & Temperature'
    )
    if fig1:
        figures['pressure_temperature'] = fig1
    
    # ── Figure 2: Heat Flux & Shear Stress ────────────────────────────────────
    fig2 = _stacked_subplots(
        [('qw', 'tab:green'), ('tauw', 'tab:purple')],
        x, data,
        'Wall Heat Flux & Shear Stress'
    )
    if fig2:
        figures['heat_flux_shear'] = fig2
    
    # ── Figure 3: y⁺ Distribution ─────────────────────────────────────────────
    if 'yplus' in data:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x, data['yplus'], color='tab:orange', lw=1.5)
        ax.axhline(1.0, color='red', ls='--', lw=1.0,
                   label='y_plus = 1  (RANS target)')
        ax.set_xlabel('x  (m)')
        ax.set_ylabel(get_ylabel('yplus'))
        ax.set_title('y⁺ Distribution', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        figures['yplus'] = fig
    
    # ── Figure 4: Boundary Layer Thicknesses ───────────────────────────────────
    fig4 = _stacked_subplots(
        [('delta', 'tab:blue'),
         ('disp', 'tab:orange'),
         ('momt', 'tab:green')],
        x, data,
        'Boundary Layer Thicknesses'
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