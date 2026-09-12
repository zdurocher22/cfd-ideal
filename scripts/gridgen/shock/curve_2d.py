# scripts/gridgen/shock/curve_2d.py

"""
Extract and smooth 2D shock curve using decimation, Savitzky-Golay filtering, and spline interpolation.

Workflow:
    1. Load raw shock isosurface data (z=0 plane)
    2. Decimate raw data
    3. Apply Savitzky-Golay filter to smoothen
    4. Fit monotonic cubic spline (PCHIP) to smoothed data
    5. Evaluate at uniform/clustered points
    6. Save to CSV for Pointwise grid generation
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
from dataclasses import dataclass
import tecplot as tp
from tecplot.constant import ReadDataOption
from scipy.signal import savgol_filter
from scipy.interpolate import PchipInterpolator


@dataclass
class SmoothedShockCurve:
    """Result of shock curve smoothing (adaptive decimation + PCHIP spline)"""
    x_raw: np.ndarray      # Original x coordinates
    y_raw: np.ndarray      # Original y coordinates
    x_smooth: np.ndarray   # Smoothed x coordinates (evaluation points)
    y_smooth: np.ndarray   # Smoothed y coordinates (evaluation points)
    x0: float              # Shock nose x-position (minimum x)
    rms_error: float       # RMS fitting error (residual from decimated data)
    decimation_factor: int # Base decimation factor (higher = more aggressive near nose)
    savgol_window: int     # Unused (kept for compatibility, always 0)
    savgol_polyorder: int  # Unused (kept for compatibility, always 0)
    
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
    decimation, Savitzky-Golay filtering, and monotonic spline interpolation.
    
    Workflow:
        1. Decimate raw shock data by factor (e.g., every 10th point)
        2. Apply Savitzky-Goyal filter to smoothen
        3. Fit monotonic cubic spline (PCHIP) to smoothed data
        4. Evaluate at uniform or clustered points
    
    Usage:
    ------
    extractor = ShockCurve2DExtractor(
        isosurface_file="grid/mach_isosurf.dat",
        x_end=1.2954,  # RAMC total length
        z_tolerance=1e-10,
    )
    
    # Extract raw data and create smooth curve
    smooth_result = extractor.create_smooth_curve(
        num_points=200,
        decimation_factor=10,
        savgol_window=21,
        savgol_polyorder=3
    )
    
    # Save
    smooth_result.save_csv("grid/shock_curve_2d.csv")
    """
    
    def __init__(self,
                isosurface_file: Path,
                x_end: float,
                z_tolerance: float = 1e-10,
                x_clustering_power: float = 1.0,
                verbose: bool = True):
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
        """
        self.iso_file = Path(isosurface_file)
        self.x_end = x_end
        self.z_tol = z_tolerance
        self.x_power = x_clustering_power
        self.verbose = verbose
        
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
    
    def _smooth_shock_data(self, 
                          x: np.ndarray, 
                          y: np.ndarray,
                          decimation_factor: int = 10) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Smooth shock curve via adaptive decimation and spline interpolation.
        
        Parameters
        ----------
        x, y : np.ndarray
            Raw shock curve data (sorted by x)
        decimation_factor : int
            Base decimation factor (e.g., 10 means stronger decimation near nose)
        
        Returns
        -------
        x_dec : np.ndarray
            Decimated x coordinates
        y_dec : np.ndarray
            Decimated y coordinates
        rms_error : float
            RMS error between full raw data and spline fit on decimated data
        """
        if self.verbose:
            print(f"\n--- Smoothing Shock Data (Adaptive Decimation) ---")
            print(f"  Input points: {len(x)}")
        
        # Adaptive decimation: stronger near nose, weaker downstream
        # Normalize x to [0, 1]
        x_min = np.min(x)
        x_max = np.max(x)
        x_norm = (x - x_min) / (x_max - x_min)
        
        # Decimation factor varies: higher near nose (more aggressive decimation)
        # Use a cubic function: decim(t) = decimation_factor * (1 + t^3)
        # At t=0 (nose): decim = decimation_factor
        # At t=1 (tail): decim = 2 * decimation_factor
        decim_array = decimation_factor * (1.0 + x_norm**3)
        
        # Keep point if random < 1/decim, or always keep first/last
        keep_mask = np.concatenate([
            [True],  # Always keep first point (nose)
            np.random.rand(len(x) - 2) < (1.0 / decim_array[1:-1]),
            [True]   # Always keep last point
        ])
        
        x_dec = x[keep_mask]
        y_dec = y[keep_mask]
        
        if self.verbose:
            print(f"  Adaptive decimation result: {len(x_dec)} points kept ({100*len(x_dec)//len(x)}%)")
            print(f"    Near nose (x_norm=0): ~{int(decimation_factor)}x decimation")
            print(f"    At tail (x_norm=1): ~{int(2*decimation_factor)}x decimation")
        
        # Calculate RMS error between full dataset and spline fit on decimated data
        sort_idx = np.argsort(x_dec)
        spline = PchipInterpolator(x_dec[sort_idx], y_dec[sort_idx])
        y_fit_full = spline(x)
        rms_error = np.sqrt(np.mean((y - y_fit_full)**2))
        
        if self.verbose:
            print(f"  RMS error (full data vs decimated spline): {rms_error:.6e}")
        
        return x_dec, y_dec, rms_error
    
    def _evaluate_spline(self, 
                        x_eval: np.ndarray,
                        x_smooth: np.ndarray,
                        y_smooth: np.ndarray) -> np.ndarray:
        """
        Evaluate monotonic spline (PCHIP) at given x points.
        
        Parameters
        ----------
        x_eval : np.ndarray
            Evaluation points
        x_smooth : np.ndarray
            Smoothed x coordinates (from decimation + SavGol)
        y_smooth : np.ndarray
            Smoothed y coordinates (from decimation + SavGol)
        
        Returns
        -------
        y : np.ndarray
            Interpolated y values at x_eval
        """
        # Create monotonic spline (PCHIP = Piecewise Cubic Hermite Interpolating Polynomial)
        spline = PchipInterpolator(x_smooth, y_smooth)
        y_eval = spline(x_eval)
        
        return y_eval
    
    def create_smooth_curve(self,
                           num_points: int = 200,
                           decimation_factor: int = 10) -> SmoothedShockCurve:
        """
        Create smooth shock curve from raw data.
        
        Workflow:
            1. Extract raw data from Tecplot file
            2. Adaptively decimate (stronger near nose, weaker downstream)
            3. Fit monotonic spline (PCHIP) to decimated data
            4. Sample num_points from spline
            5. Extend to domain boundaries
        
        Parameters
        ----------
        num_points : int
            Number of points to sample from fitted spline
        decimation_factor : int
            Base decimation factor (higher = more aggressive near nose)
        
        Returns
        --------
        result : SmoothedShockCurve
            Smoothed shock curve with sampled points
        """
        if self.x_raw is None:
            self.extract_raw()
        
        # Decimate adaptively
        x_dec, y_dec, rms_error = self._smooth_shock_data(
            self.x_raw, self.y_raw,
            decimation_factor=decimation_factor
        )
        
        # Sample num_points from spline
        x0 = np.min(self.x_raw)
        
        if self.x_power == 1.0:
            # Uniform sampling
            x_eval = np.linspace(x0, self.x_end, num_points)
        else:
            # Non-uniform sampling: cluster points near nose using power law
            t = np.linspace(0, 1, num_points)
            x_eval = x0 + (self.x_end - x0) * t**self.x_power
            
            if self.verbose:
                print(f"  Non-uniform x sampling: power = {self.x_power}")
        
        # Evaluate spline at sampled points
        y_eval = self._evaluate_spline(x_eval, x_dec, y_dec)
        
        # Ensure first point is at y=0 (shock nose)
        y_eval[0] = 0.0
        
        if self.verbose:
            print(f"\n--- Curve Sampling ---")
            print(f"  Sampled {num_points} points from spline")
            print(f"  x range: {x_eval.min():.6f} to {x_eval.max():.6f}")
            print(f"  y range: {y_eval.min():.6f} to {y_eval.max():.6f}")
        
        return SmoothedShockCurve(
            x_raw=self.x_raw,
            y_raw=self.y_raw,
            x_smooth=x_eval,
            y_smooth=y_eval,
            x0=x0,
            rms_error=rms_error,
            decimation_factor=decimation_factor,
            savgol_window=0,
            savgol_polyorder=0,
        )
    
    def plot_smoothing_pipeline(self,
                               decimation_factor: int = 10,
                               savgol_window: int = 51,
                               savgol_polyorder: int = 3):
        """
        Plot diagnostic figure showing all stages of the smoothing pipeline on one figure.
        Shows: raw data -> decimated -> after SavGol -> final spline curve
        
        Parameters
        ----------
        decimation_factor : int
            Decimation factor to use
        savgol_window : int
            Savitzky-Golay window length
        savgol_polyorder : int
            Savitzky-Golay polynomial order
        """
        import matplotlib.pyplot as plt
        
        if self.x_raw is None:
            self.extract_raw()
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Step 1: Raw data
        ax = axes[0, 0]
        ax.scatter(self.x_raw, self.y_raw, s=20, alpha=0.6, color='blue')
        ax.set_xlabel('x  (m)', fontweight='bold', fontsize=10)
        ax.set_ylabel('y  (m)', fontweight='bold', fontsize=10)
        ax.set_title(f'Step 1: Raw Data ({len(self.x_raw)} points)', fontweight='bold', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Step 2: After decimation
        x_dec = self.x_raw[::decimation_factor]
        y_dec = self.y_raw[::decimation_factor]
        
        ax = axes[0, 1]
        ax.scatter(self.x_raw, self.y_raw, s=10, alpha=0.3, color='gray', label='Raw data')
        ax.scatter(x_dec, y_dec, s=30, alpha=0.8, color='green', label=f'Decimated ({len(x_dec)} pts)')
        ax.set_xlabel('x  (m)', fontweight='bold', fontsize=10)
        ax.set_ylabel('y  (m)', fontweight='bold', fontsize=10)
        ax.set_title(f'Step 2: After Decimation (factor={decimation_factor})', fontweight='bold', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        
        # Step 3: After Savitzky-Golay filter
        window = min(savgol_window, len(y_dec))
        if window % 2 == 0:
            window -= 1
        if window < savgol_polyorder + 1:
            window = savgol_polyorder + 1
            if window % 2 == 0:
                window += 1
        
        y_savgol = savgol_filter(y_dec, window_length=window, polyorder=savgol_polyorder)
        
        ax = axes[1, 0]
        ax.scatter(self.x_raw, self.y_raw, s=10, alpha=0.2, color='gray', label='Raw data')
        ax.plot(x_dec, y_dec, 'o-', markersize=5, alpha=0.5, color='green', label='Decimated', linewidth=1)
        ax.plot(x_dec, y_savgol, 's-', markersize=5, alpha=0.8, color='red', label=f'SavGol (w={window}, p={savgol_polyorder})', linewidth=1.5)
        ax.set_xlabel('x  (m)', fontweight='bold', fontsize=10)
        ax.set_ylabel('y  (m)', fontweight='bold', fontsize=10)
        ax.set_title('Step 3: After Savitzky-Golay Filter', fontweight='bold', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        
        # Step 4: Final spline curve
        x0 = np.min(self.x_raw)
        x_eval = np.linspace(x0, self.x_end, 500)
        
        sort_idx = np.argsort(x_dec)
        spline = PchipInterpolator(x_dec[sort_idx], y_savgol[sort_idx])
        y_eval = spline(x_eval)
        y_eval[0] = 0.0
        
        ax = axes[1, 1]
        ax.scatter(self.x_raw, self.y_raw, s=10, alpha=0.3, color='gray', label='Raw data')
        ax.plot(x_dec, y_savgol, 'o', markersize=6, alpha=0.6, color='green', label='Control points')
        ax.plot(x_eval, y_eval, '-', linewidth=2.5, color='red', label='PCHIP Spline')
        ax.set_xlabel('x  (m)', fontweight='bold', fontsize=10)
        ax.set_ylabel('y  (m)', fontweight='bold', fontsize=10)
        ax.set_title('Step 4: Final Spline Interpolation', fontweight='bold', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        
        plt.tight_layout()
        plt.show()
    
    def plot_comparison(self, smooth_result: SmoothedShockCurve,
                       figsize: Tuple[float, float] = (12, 6)):
        """
        Plot raw vs smoothed shock curves.
        
        Parameters
        ----------
        smooth_result : SmoothedShockCurve
            Result from create_smooth_curve()
        figsize : tuple
            Figure size
        """
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Build method description for legend
        method_label = (f"Smoothed: Decimation ({smooth_result.decimation_factor}x) + "
                       f"SavGol (w={smooth_result.savgol_window}, p={smooth_result.savgol_polyorder}) + PCHIP")
        
        # Raw vs smoothed
        ax1.scatter(self.x_raw, self.y_raw, s=10, alpha=0.5, label='Raw data')
        ax1.plot(smooth_result.x_smooth, smooth_result.y_smooth, 'r-', lw=2, label=method_label)
        ax1.axvline(smooth_result.x0, color='g', linestyle='--', alpha=0.5, label=f'Nose x₀={smooth_result.x0:.4f}')
        ax1.set_xlabel('x  (m)', fontweight='bold')
        ax1.set_ylabel('y  (m)', fontweight='bold')
        ax1.set_title('Shock Curve: Raw vs Smoothed', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=9)
        
        # Residuals: recreate spline and evaluate on raw data
        sort_idx = np.argsort(smooth_result.x_smooth)
        spline = PchipInterpolator(smooth_result.x_smooth[sort_idx], smooth_result.y_smooth[sort_idx])
        y_fit_raw = spline(self.x_raw)
        residuals = self.y_raw - y_fit_raw
        
        ax2.scatter(self.x_raw, residuals, s=10, alpha=0.5)
        ax2.axhline(0, color='r', linestyle='--', lw=1)
        ax2.set_xlabel('x  (m)', fontweight='bold')
        ax2.set_ylabel('Residual  (m)', fontweight='bold')
        ax2.set_title(f'Smoothing Residuals (RMS={smooth_result.rms_error:.2e})', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig