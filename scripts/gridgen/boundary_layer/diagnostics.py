# scripts/gridgen/boundary_layer/diagnostics.py

"""
Visualization and diagnostics for boundary layer results.

Produces publication-quality plots of:
  - BL thicknesses (δ, δ*, θ)
  - Skin friction and Stanton number
  - Shape factor and Reynolds number
  - Temperature ratio effects
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .compressible_bl import BLResult


class BLDiagnostics:
    """
    Diagnostics and visualization for BL results.
    
    Usage:
    ------
    diag = BLDiagnostics(bl_result)
    diag.print_summary()
    figs = diag.generate_all_plots()
    diag.save_plots(output_dir)
    """
    
    def __init__(self, result: BLResult, figsize: Tuple[int, int] = (10, 6)):
        """
        Initialize diagnostics.
        
        Parameters
        ----------
        result : BLResult
            Computed boundary layer result
        figsize : tuple
            Default figure size (width, height) in inches
        """
        self.result = result
        self.figsize = figsize
        self.figures: Dict[str, Figure] = {}
    
    def print_summary(self):
        """Print summary statistics"""
        print(self.result.summary_string())
    
    def generate_all_plots(self) -> Dict[str, Figure]:
        """
        Generate all diagnostic plots.
        
        Returns:
        --------
        figures : dict
            Keys: plot names
            Values: matplotlib Figure objects
        """
        self.figures['thicknesses'] = self._plot_thicknesses()
        self.figures['friction_heat'] = self._plot_friction_and_heat()
        self.figures['shape_reynolds'] = self._plot_shape_and_reynolds()
        self.figures['temperature'] = self._plot_temperature_ratio()
        
        return self.figures
    
    # ─────────────────────────────────────────────────────────────
    # Individual Plots
    # ─────────────────────────────────────────────────────────────
    
    def _plot_thicknesses(self) -> Figure:
        """
        Plot boundary layer thicknesses: δ, δ*, θ
        
        Returns:
        --------
        fig : Figure
        """
        fig, axes = plt.subplots(3, 1, figsize=self.figsize, sharex=True)
        
        # δ (outer edge)
        axes[0].plot(self.result.x, self.result.delta, 
                    color='tab:blue', lw=2, label='δ (outer edge)')
        axes[0].set_ylabel('δ  (m)', fontsize=11, fontweight='bold')
        axes[0].set_title('Boundary Layer Thicknesses', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc='best')
        
        # δ* (displacement)
        axes[1].plot(self.result.x, self.result.delta_star,
                    color='tab:orange', lw=2, label='δ* (displacement)')
        axes[1].set_ylabel('δ*  (m)', fontsize=11, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc='best')
        
        # θ (momentum)
        axes[2].plot(self.result.x, self.result.theta,
                    color='tab:green', lw=2, label='θ (momentum)')
        axes[2].set_ylabel('θ  (m)', fontsize=11, fontweight='bold')
        axes[2].set_xlabel('x  (m)', fontsize=11, fontweight='bold')
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc='best')
        
        plt.tight_layout()
        return fig
    
    def _plot_friction_and_heat(self) -> Figure:
        """
        Plot skin friction coefficient and Stanton number.
        
        Returns:
        --------
        fig : Figure
        """
        fig, axes = plt.subplots(2, 1, figsize=self.figsize, sharex=True)
        
        # Skin friction
        axes[0].plot(self.result.x, self.result.cf,
                    color='tab:red', lw=2, label='C_f')
        axes[0].set_ylabel('C_f  (–)', fontsize=11, fontweight='bold')
        axes[0].set_title('Skin Friction & Heat Transfer', fontsize=12, fontweight='bold')
        axes[0].set_yscale('log')
        axes[0].grid(True, alpha=0.3, which='both')
        axes[0].legend(loc='best')
        
        # Stanton number
        axes[1].plot(self.result.x, self.result.St,
                    color='tab:brown', lw=2, label='St')
        axes[1].set_ylabel('St  (–)', fontsize=11, fontweight='bold')
        axes[1].set_xlabel('x  (m)', fontsize=11, fontweight='bold')
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3, which='both')
        axes[1].legend(loc='best')
        
        plt.tight_layout()
        return fig
    
    def _plot_shape_and_reynolds(self) -> Figure:
        """
        Plot shape factor H and momentum-thickness Reynolds number.
        
        Returns:
        --------
        fig : Figure
        """
        fig, axes = plt.subplots(2, 1, figsize=self.figsize, sharex=True)
        
        # Shape factor
        axes[0].plot(self.result.x, self.result.H,
                    color='tab:purple', lw=2, label='H = δ*/θ')
        axes[0].axhline(1.0, color='gray', ls='--', lw=1, alpha=0.5, label='Blasius (H=1)')
        axes[0].set_ylabel('H  (–)', fontsize=11, fontweight='bold')
        axes[0].set_title('Boundary Layer Shape & Reynolds Number', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc='best')
        
        # Reynolds number (log scale)
        axes[1].plot(self.result.x, self.result.Re_theta,
                    color='tab:cyan', lw=2, label='Re_θ')
        axes[1].set_ylabel('Re_θ  (–)', fontsize=11, fontweight='bold')
        axes[1].set_xlabel('x  (m)', fontsize=11, fontweight='bold')
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3, which='both')
        axes[1].legend(loc='best')
        
        plt.tight_layout()
        return fig
    
    def _plot_temperature_ratio(self) -> Figure:
        """
        Plot reference temperature ratio T'/T1.
        
        Returns:
        --------
        fig : Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(self.result.x, self.result.T_ratio,
               color='tab:pink', lw=2, label="T'/T_∞")
        ax.axhline(1.0, color='gray', ls='--', lw=1, alpha=0.5, label='Incompressible (T\'=T)')
        ax.set_xlabel('x  (m)', fontsize=11, fontweight='bold')
        ax.set_ylabel("T'/T_∞  (–)", fontsize=11, fontweight='bold')
        ax.set_title('Reference Temperature Ratio (Compressibility Effect)', 
                    fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
        
        plt.tight_layout()
        return fig
    
    # ─────────────────────────────────────────────────────────────
    # File I/O
    # ─────────────────────────────────────────────────────────────
    
    def save_plots(self, output_dir: Path, dpi: int = 300):
        """
        Save all generated plots to PNG files.
        
        Parameters
        ----------
        output_dir : Path
            Directory to save plots
        dpi : int
            Resolution (dots per inch)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.figures:
            print("No plots generated yet. Call generate_all_plots() first.")
            return
        
        for name, fig in self.figures.items():
            filepath = output_dir / f"bl_{name}.png"
            fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
            print(f"  ✓ {filepath.name}")
    
    def show_all(self):
        """Display all plots interactively"""
        if not self.figures:
            self.generate_all_plots()
        plt.show()