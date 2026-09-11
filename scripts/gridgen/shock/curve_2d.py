# scripts/gridgen/shock/curve_2d.py

"""
Extract and smooth 2D shock curve using truncated algebraic series.

Workflow:
    1. Load raw shock isosurface data (z=0 plane)
    2. Extract shock nose position x₀
    3. Fit shock equation: y = a₁√(x-x₀) + a₂∛(x-x₀)
    4. Evaluate at uniform/clustered points
    5. Save to CSV for Pointwise grid generation
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
from dataclasses import dataclass
import tecplot as tp
from tecplot.constant import ReadDataOption
from scipy.optimize import nnls


@dataclass
class SmoothedShockCurve:
    """Result of shock curve fitting"""
    x_raw: np.ndarray      # Original x coordinates
    y_raw: np.ndarray      # Original y coordinates
    x_smooth: np.ndarray   # Fitted x coordinates (evaluation points)
    y_smooth: np.ndarray   # Fitted y coordinates (evaluation points)
    x0: float              # Shock nose x-position
    a0: float              # Coefficient for x (linear term)
    a1: float              # Coefficient for (x-x₀)^(1/2)
    a2: float              # Coefficient for (x-x₀)^(1/3)
    a3: float              # Coefficient for (x-x₀)^(2/3)
    a4: float              # Coefficient for (x-x₀)^(3/4)
    a5: float              # Coefficient for (x-x₀)^(1/4)
    a6: float              # Coefficient for (x-x₀)^(1/5)
    rms_error: float       # RMS fitting error
    
    def to_dataframe(self) -> pd.DataFrame:
        """Export as DataFrame"""
        return pd.DataFrame({'x': self.x_smooth, 'y': self.y_smooth})
    
    def save_csv(self, filepath: Path) -> Path:
        """Save to CSV"""
        filepath = Path(filepath)
        df = self.to_dataframe()
        df.to_csv(filepath, index=False)
        return filepath


class ShockCurve2DExtractor:
    """
    Extract 2D shock curve (at z=0) from 3D Tecplot isosurface using
    truncated algebraic series fitting.
    
    Shock equation: y(x) = a₀·x + a₁(x-x₀)^(1/2) + a₂(x-x₀)^(1/3) + a₃(x-x₀)^(2/3) + a₄(x-x₀)^(3/4) + a₅(x-x₀)^(1/4) + a₆(x-x₀)^(1/5)
    
    Usage:
    ------
    extractor = ShockCurve2DExtractor(
        isosurface_file="grid/mach_isosurf.dat",
        x_end=1.2954,  # RAMC total length
        z_tolerance=1e-10,
    )
    
    # Extract raw data
    x_raw, y_raw = extractor.extract_raw()
    
    # Fit shock series
    smooth_result = extractor.create_smooth_curve(num_points=200)
    
    # Save
    smooth_result.save_csv("grid/shock_curve_2d.csv")
    """
    
    def __init__(self,
                isosurface_file: Path,
                x_end: float,
                z_tolerance: float = 1e-10,
                x_clustering_power: float = 1.0,
                verbose: bool = True,
                prevent_negative_coefficients: bool = False):
        """
        Initialize extractor.
        
        Parameters
        ----------
        isosurface_file : Path
            Path to Tecplot isosurface file
        x_end : float
            x-coordinate to extend curve to (e.g., RAMC total length) [m]
        z_tolerance : float
            Tolerance for z=0 plane filtering
        x_clustering_power : float
            Power for non-uniform x sampling (clusters points near nose)
            1.0 = uniform, 2.0 = quadratic (more clustering near nose)
        verbose : bool
            Print diagnostics
        prevent_negative_coefficients : bool
            If True, use nonnegative least squares (NNLS) fitting.
            If False, use standard least squares fitting.
            Default: False (standard least squares)
        """
        self.iso_file = Path(isosurface_file)
        self.x_end = x_end
        self.z_tol = z_tolerance
        self.x_power = x_clustering_power
        self.verbose = verbose
        self.prevent_negative_coefficients = prevent_negative_coefficients
        
        self.x_raw: Optional[np.ndarray] = None
        self.y_raw: Optional[np.ndarray] = None
        
        if not self.iso_file.exists():
            raise FileNotFoundError(f"Isosurface file not found: {self.iso_file}")

    def extract_raw(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract raw 2D shock curve at z=0.
        
        Returns:
        --------
        x, y : np.ndarray
            Raw coordinates sorted by x
        """
        if self.verbose:
            print(f"Loading {self.iso_file}...")
        
        tp.new_layout()
        dataset = tp.data.load_tecplot(
            str(self.iso_file),
            read_data_option=ReadDataOption.Replace,
            reset_style=True
        )
        
        zone = dataset.zone(0)
        x = zone.values('x').as_numpy_array()
        y = zone.values('y').as_numpy_array()
        z = zone.values('z').as_numpy_array()
        
        # Filter for z ≈ 0
        z_abs = np.abs(z)
        mask = z_abs < self.z_tol
        n_found = mask.sum()
        
        if self.verbose:
            print(f"\n--- Extraction ---")
            print(f"  Nodes at z=0 (tol={self.z_tol:.1e}): {n_found}")
        
        if n_found == 0:
            raise ValueError(
                f"No points found at z=0 with tolerance {self.z_tol}. "
                f"Check z distribution and increase z_tolerance."
            )
        
        self.x_raw = x[mask]
        self.y_raw = y[mask]
        
        # Sort by x
        sort_idx = np.argsort(self.x_raw)
        self.x_raw = self.x_raw[sort_idx]
        self.y_raw = self.y_raw[sort_idx]
        
        if self.verbose:
            print(f"  Extracted {len(self.x_raw)} points")
            print(f"  x range: {self.x_raw.min():.6f} to {self.x_raw.max():.6f}")
            print(f"  y range: {self.y_raw.min():.6f} to {self.y_raw.max():.6f}")
        
        return self.x_raw, self.y_raw
    
    def _fit_shock_series(self, x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float, float]:
        """
        Fit shock equation using least-squares (or nonnegative least-squares if enabled):
        y = a₀·x + a₁(x-x₀)^(1/2) + a₂(x-x₀)^(1/3) + a₃(x-x₀)^(2/3) + a₄(x-x₀)^(3/4) + a₅(x-x₀)^(1/4) + a₆(x-x₀)^(1/5)
        
        Weights increase toward the shock nose (blunt leading edge) to prioritize fit accuracy near x₀.
        
        Parameters
        ----------
        x, y : np.ndarray
            Raw shock curve data (sorted by x)
        
        Returns
        -------
        x0 : float
            Shock nose position (= min(x))
        a0 : float
            Coefficient for x (linear term)
        a1 : float
            Coefficient for (x-x₀)^(1/2)
        a2 : float
            Coefficient for (x-x₀)^(1/3)
        a3 : float
            Coefficient for (x-x₀)^(2/3)
        a4 : float
            Coefficient for (x-x₀)^(3/4)
        a5 : float
            Coefficient for (x-x₀)^(1/4)
        a6 : float
            Coefficient for (x-x₀)^(1/5)
        rms_error : float
            RMS fitting error (unweighted)
        """
        # Set x₀ to minimum x
        x0 = np.min(x)
        dx = x - x0
        
        if self.verbose:
            print(f"\n--- Fitting Shock Series ({'Nonnegative ' if self.prevent_negative_coefficients else 'Weighted '}Least Squares) ---")
            print(f"  Shock nose position x₀: {x0:.6f}")
        
        # Compute weights: higher weight near shock nose (smaller dx)
        # Weight function: w(x) = 1 / (1 + distance_normalized)
        # This gives w ≈ 1 near nose and w → 0 as we move downstream
        dx_max = np.max(dx)
        if dx_max > 0:
            distance_normalized = dx / dx_max
            weights = 1.0 / (1.0 + distance_normalized)
        else:
            weights = np.ones_like(dx)
        
        # Normalize weights to have mean = 1 (preserves scale)
        weights = weights / np.mean(weights)
        
        if self.verbose:
            print(f"  Weight range: {weights.min():.4f} to {weights.max():.4f}")
        
        # Build design matrix: [x, (x-x₀)^(1/2), (x-x₀)^(1/3), (x-x₀)^(2/3), (x-x₀)^(3/4), (x-x₀)^(1/4), (x-x₀)^(1/5)]
        A = np.column_stack([
            x,                     # a₀ coefficient (linear term)
            np.power(dx, 1/2),     # a₁ coefficient
            np.power(dx, 1/3),     # a₂ coefficient
            np.power(dx, 2/3),     # a₃ coefficient
            np.power(dx, 3/4),     # a₄ coefficient
            np.power(dx, 1/4),     # a₅ coefficient
            np.power(dx, 1/5)      # a₆ coefficient
        ])
        
        # Choose fitting method based on prevent_negative_coefficients flag
        if self.prevent_negative_coefficients:
            # Nonnegative least squares (NNLS)
            # Normalize by weights and solve NNLS
            sqrt_weights = np.sqrt(weights)
            A_weighted = A * sqrt_weights[:, np.newaxis]
            y_weighted = y * sqrt_weights
            
            # NNLS solves: min ||A*x - b||² subject to x >= 0
            coeff, residual = nnls(A_weighted, y_weighted)
            
            if self.verbose:
                print(f"  Method: Nonnegative Least Squares (NNLS)")
                print(f"  NNLS residual: {residual:.6e}")
        else:
            # Standard weighted least squares
            A_weighted = A * np.sqrt(weights)[:, np.newaxis]
            y_weighted = y * np.sqrt(weights)
            
            # Solve weighted least-squares: min ||A_weighted*coeff - y_weighted||²
            coeff, residuals, rank, s = np.linalg.lstsq(A_weighted, y_weighted, rcond=None)
            
            if self.verbose:
                print(f"  Method: Weighted Least Squares")
        
        a0, a1, a2, a3, a4, a5, a6 = coeff
        
        # Calculate RMS error (unweighted, for reference)
        y_fit = a0 * x + a1 * np.power(dx, 1/2) + a2 * np.power(dx, 1/3) + a3 * np.power(dx, 2/3) + a4 * np.power(dx, 3/4) + a5 * np.power(dx, 1/4) + a6 * np.power(dx, 1/5)
        rms_error = np.sqrt(np.mean((y - y_fit)**2))
        
        if self.verbose:
            print(f"  Fitted coefficients:")
            print(f"    a₀ (linear term): {a0:.6e}")
            print(f"    a₁ (^(1/2) term): {a1:.6e}")
            print(f"    a₂ (^(1/3) term): {a2:.6e}")
            print(f"    a₃ (^(2/3) term): {a3:.6e}")
            print(f"    a₄ (^(3/4) term): {a4:.6e}")
            print(f"    a₅ (^(1/4) term): {a5:.6e}")
            print(f"    a₆ (^(1/5) term): {a6:.6e}")
            print(f"  RMS fitting error: {rms_error:.6e}")
        
        return x0, a0, a1, a2, a3, a4, a5, a6, rms_error
    
    def _evaluate_shock(self, x: np.ndarray, x0: float, a0: float, a1: float, a2: float, a3: float, a4: float, a5: float, a6: float) -> np.ndarray:
        """
        Evaluate shock equation at given x points.
        
        Parameters
        ----------
        x : np.ndarray
            Evaluation points
        x0 : float
            Shock nose position
        a0 : float
            Coefficient for x (linear term)
        a1 : float
            Coefficient for (x-x₀)^(1/2)
        a2 : float
            Coefficient for (x-x₀)^(1/3)
        a3 : float
            Coefficient for (x-x₀)^(2/3)
        a4 : float
            Coefficient for (x-x₀)^(3/4)
        a5 : float
            Coefficient for (x-x₀)^(1/4)
        a6 : float
            Coefficient for (x-x₀)^(1/5)
        
        Returns
        -------
        y : np.ndarray
            Shock ordinates at x
        """
        dx = x - x0
        y = a0 * x + a1 * np.power(dx, 1/2) + a2 * np.power(dx, 1/3) + a3 * np.power(dx, 2/3) + a4 * np.power(dx, 3/4) + a5 * np.power(dx, 1/4) + a6 * np.power(dx, 1/5)
        return y
    
    def create_smooth_curve(self, num_points: int = 200) -> SmoothedShockCurve:
        """
        Create smooth shock curve from fitted series.
        
        Workflow:
            1. Extract raw data
            2. Fit shock equation: y = a₀·x + a₁(x-x₀)^(1/2) + a₂(x-x₀)^(1/3) + a₃(x-x₀)^(2/3) + a₄(x-x₀)^(3/4) + a₅(x-x₀)^(1/4) + a₆(x-x₀)^(1/5)
            3. Sample num_points from fitted curve
            4. Extend to domain boundaries
        
        Parameters
        ----------
        num_points : int
            Number of points to sample from fitted curve
        
        Returns
        --------
        result : SmoothedShockCurve
            Fitted shock curve with parameters and sampled points
        """
        if self.x_raw is None:
            self.extract_raw()
        
        # Fit shock series
        x0, a0, a1, a2, a3, a4, a5, a6, rms_error = self._fit_shock_series(self.x_raw, self.y_raw)
        
        # Sample num_points from fitted curve
        if self.x_power == 1.0:
            # Uniform sampling
            x_eval = np.linspace(x0, self.x_end, num_points)
        else:
            # Non-uniform sampling: cluster points near nose using power law
            t = np.linspace(0, 1, num_points)
            x_eval = x0 + (self.x_end - x0) * t**self.x_power
            
            if self.verbose:
                print(f"  Non-uniform x sampling: power = {self.x_power}")
        
        # Evaluate shock at sampled points
        y_eval = self._evaluate_shock(x_eval, x0, a0, a1, a2, a3, a4, a5, a6)
        
        # Ensure first point is at y=0 (shock nose)
        y_eval[0] = 0.0
        
        if self.verbose:
            print(f"\n--- Curve Sampling ---")
            print(f"  Sampled {num_points} points from fitted curve")
            print(f"  x range: {x_eval.min():.6f} to {x_eval.max():.6f}")
            print(f"  y range: {y_eval.min():.6f} to {y_eval.max():.6f}")
        
        return SmoothedShockCurve(
            x_raw=self.x_raw,
            y_raw=self.y_raw,
            x_smooth=x_eval,
            y_smooth=y_eval,
            x0=x0,
            a0=a0,
            a1=a1,
            a2=a2,
            a3=a3,
            a4=a4,
            a5=a5,
            a6=a6,
            rms_error=rms_error,
        )
    
    def plot_comparison(self, smooth_result: SmoothedShockCurve,
                       figsize: Tuple[float, float] = (12, 6)):
        """
        Plot raw vs fitted shock curves with fitted equation in legend.
        
        Parameters
        ----------
        smooth_result : SmoothedShockCurve
            Result from create_smooth_curve()
        figsize : tuple
            Figure size
        """
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Build equation string for legend
        eq_parts = []
        if smooth_result.a0 > 1e-10:
            eq_parts.append(f"a₀·x")
        if smooth_result.a1 > 1e-10:
            eq_parts.append(f"a₁·(x-x₀)^(1/2)")
        if smooth_result.a2 > 1e-10:
            eq_parts.append(f"a₂·(x-x₀)^(1/3)")
        if smooth_result.a3 > 1e-10:
            eq_parts.append(f"a₃·(x-x₀)^(2/3)")
        if smooth_result.a4 > 1e-10:
            eq_parts.append(f"a₄·(x-x₀)^(3/4)")
        if smooth_result.a5 > 1e-10:
            eq_parts.append(f"a₅·(x-x₀)^(1/4)")
        if smooth_result.a6 > 1e-10:
            eq_parts.append(f"a₆·(x-x₀)^(1/5)")
        
        equation_str = " + ".join(eq_parts) if eq_parts else "y(x)"
        fit_label = f"Fitted: y = {equation_str}"
        
        # Raw vs fitted
        ax1.scatter(self.x_raw, self.y_raw, s=10, alpha=0.5, label='Raw data')
        ax1.plot(smooth_result.x_smooth, smooth_result.y_smooth, 'r-', lw=2, label=fit_label)
        ax1.axvline(smooth_result.x0, color='g', linestyle='--', alpha=0.5, label=f'Nose x₀={smooth_result.x0:.4f}')
        ax1.set_xlabel('x  (m)', fontweight='bold')
        ax1.set_ylabel('y  (m)', fontweight='bold')
        ax1.set_title('Shock Curve: Raw vs Fitted', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=9)
        
        # Residuals
        y_fit_raw = self._evaluate_shock(self.x_raw, smooth_result.x0, smooth_result.a0, smooth_result.a1, smooth_result.a2, smooth_result.a3, smooth_result.a4, smooth_result.a5, smooth_result.a6)
        residuals = self.y_raw - y_fit_raw
        ax2.scatter(self.x_raw, residuals, s=10, alpha=0.5)
        ax2.axhline(0, color='r', linestyle='--', lw=1)
        ax2.set_xlabel('x  (m)', fontweight='bold')
        ax2.set_ylabel('Residual  (m)', fontweight='bold')
        ax2.set_title(f'Fitting Residuals (RMS={smooth_result.rms_error:.2e})', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig