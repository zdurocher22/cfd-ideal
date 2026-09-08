"""
plot_convergence.py

Visualize US3D convergence output.

Returns matplotlib figure objects instead of calling plt.show().
"""

from typing import Dict, Optional
import numpy as np
import matplotlib.pyplot as plt


def plot_convergence_residuals(
    iterations: np.ndarray,
    residuals: np.ndarray,
    cfl: Optional[np.ndarray] = None,
) -> plt.Figure:
    """
    Plot residual and CFL convergence.
    
    Args:
        iterations: iteration numbers
        residuals: residual values
        cfl: optional CFL values
        
    Returns:
        Matplotlib figure
    """
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    # Plot residual on left axis
    with np.errstate(invalid='ignore'):
        logres = np.log10(np.where(residuals > 0, residuals, np.nan))
    
    ax1.plot(iterations, logres, label='log10(residual)', color='tab:blue', marker='o', markersize=3, linestyle='none')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('log10(residual)', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(True, alpha=0.3)
    
    # Plot CFL on right axis (if provided)
    if cfl is not None:
        ax2 = ax1.twinx()
        with np.errstate(invalid='ignore'):
            logcfl = np.log10(np.where(cfl > 0, cfl, np.nan))
        ax2.plot(iterations, logcfl, label='log10(CFL)', color='tab:orange', marker='s', markersize=3, linestyle='none')
        ax2.set_ylabel('log10(CFL)', color='tab:orange')
        ax2.tick_params(axis='y', labelcolor='tab:orange')
        
        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    else:
        ax1.legend()
    
    # fig.suptitle('Residual and CFL Convergence', fontsize=12, fontweight='bold')
    fig.subplots_adjust(hspace=0.25, wspace=0.25)  # Reduce from default 0.4
    plt.tight_layout()
    
    return fig


def plot_integrated_forces(
    iterations: np.ndarray,
    forces: Dict[str, np.ndarray],
) -> Optional[plt.Figure]:
    """
    Plot integrated forces vs iteration.
    
    Args:
        iterations: iteration numbers
        forces: Dict of {axis: data_array}, e.g., {'x': [...], 'y': [...], 'z': [...]}
        
    Returns:
        Matplotlib figure, or None if no force data
    """
    if not forces:
        return None
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    color_map = {'x': 'tab:red', 'y': 'tab:green', 'z': 'tab:blue'}
    
    for axis, data in sorted(forces.items()):
        ax.plot(iterations, data, label=f'wallf-{axis}',
               color=color_map.get(axis, 'tab:gray'), marker='o', markersize=3, linestyle='none')
    
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Integrated Force')
    # ax.set_title('Integrated Forces', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(hspace=0.25, wspace=0.25)  # Reduce from default 0.4
    plt.tight_layout()
    
    return fig


def plot_integrated_moments(
    iterations: np.ndarray,
    moments: Dict[str, np.ndarray],
) -> Optional[plt.Figure]:
    """
    Plot integrated moments vs iteration.
    
    Args:
        iterations: iteration numbers
        moments: Dict of {axis: data_array}, e.g., {'x': [...], 'y': [...], 'z': [...]}
        
    Returns:
        Matplotlib figure, or None if no moment data
    """
    if not moments:
        return None
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    color_map = {'x': 'tab:red', 'y': 'tab:green', 'z': 'tab:blue'}
    
    for axis, data in sorted(moments.items()):
        ax.plot(iterations, data, label=f'wallm-{axis}',
               color=color_map.get(axis, 'tab:gray'), marker='o', markersize=3, linestyle='none')
    
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Integrated Moment')
    # ax.set_title('Integrated Moments', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(hspace=0.25, wspace=0.25)  # Reduce from default 0.4
    plt.tight_layout()
    
    return fig


def extract_convergence_array_data(
    variables: Dict[str, np.ndarray],
) -> tuple:
    """
    Extract arrays from convergence variable dict for plotting.
    
    Args:
        variables: Dict of {varname: np.array}
        
    Returns:
        (iterations, residuals, cfl, forces_dict, moments_dict)
    """
    # Get iterations
    if 'iter' in variables:
        iterations = variables['iter']
    elif 'iteration' in variables:
        iterations = variables['iteration']
    else:
        iterations = np.arange(len(list(variables.values())[0])) + 1
    
    # Get residuals
    residuals = variables.get('residual', variables.get('residuals'))
    
    # Get CFL
    cfl = variables.get('CFL', variables.get('cfl'))
    
    # Extract forces
    forces = {}
    for axis in ['x', 'y', 'z']:
        key = f'wallf-{axis}'
        if key in variables:
            forces[axis] = variables[key]
    
    # Extract moments
    moments = {}
    for axis in ['x', 'y', 'z']:
        key = f'wallm-{axis}'
        if key in variables:
            moments[axis] = variables[key]
    
    return iterations, residuals, cfl, forces, moments


def generate_convergence_plots(
    variables: Dict[str, np.ndarray],
) -> Dict[str, plt.Figure]:
    """
    Generate all convergence plots from variable dict.
    
    Args:
        variables: Dict of {varname: np.array} from ConvergenceReader
        
    Returns:
        Dict of {plot_name: matplotlib_figure}
    """
    iterations, residuals, cfl, forces, moments = \
        extract_convergence_array_data(variables)
    
    figures = {}
    
    # Residual plot
    if residuals is not None:
        fig = plot_convergence_residuals(iterations, residuals, cfl)
        figures['residuals_cfl'] = fig
    
    # Forces plot
    if forces:
        fig = plot_integrated_forces(iterations, forces)
        if fig:
            figures['forces'] = fig
    
    # Moments plot
    if moments:
        fig = plot_integrated_moments(iterations, moments)
        if fig:
            figures['moments'] = fig
    
    return figures