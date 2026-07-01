# scripts/gridgen/shock/curve_2d.py

"""
Extract and smooth 2D shock curve from 3D Tecplot isosurface.

Workflow:
    1. Load raw shock isosurface data (z=0 plane)
    2. Decimate to reduce noise
    3. Apply weighted moving average smoothing with extrapolation
    4. Create smooth spline interpolant
    5. Extend curve to domain boundaries (y=0 at start, x=x_end at end)
    6. Sample N points from smooth curve
    7. Save to CSV for Pointwise grid generation
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
from dataclasses import dataclass
import tecplot as tp
from tecplot.constant import ReadDataOption
from scipy.interpolate import UnivariateSpline


@dataclass
class SmoothedShockCurve:
    """Result of shock curve smoothing"""
    x_raw: np.ndarray      # Original x coordinates
    y_raw: np.ndarray      # Original y coordinates
    x_smooth: np.ndarray   # Smoothed x coordinates (evaluation points)
    y_smooth: np.ndarray   # Smoothed y coordinates (evaluation points)
    spline: UnivariateSpline  # Spline interpolant
    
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
    Extract 2D shock curve (at z=0) from 3D Tecplot isosurface with smoothing.
    
    This handles:
      - Filtering of raw noisy isosurface data
      - Decimation to reduce point count
      - Weighted moving average smoothing with boundary extrapolation
      - Creation of smooth interpolant
      - Extension to domain boundaries
      - Sampling of discrete points
    
    Usage:
    ------
    extractor = ShockCurve2DExtractor(
        isosurface_file="grid/mach_isosurf.dat",
        x_end=1.2954,  # RAMC total length
        z_tolerance=1e-10,
    )
    
    # Get raw data
    x_raw, y_raw = extractor.extract_raw()
    
    # Create smooth curve
    smooth_result = extractor.create_smooth_curve(
        decimate_factor=5,
        num_points=200
    )
    
    # Save
    smooth_result.save_csv("grid/shock_curve_2d.csv")
    """
    
    def __init__(self,
                isosurface_file: Path,
                x_end: float,
                z_tolerance: float = 1e-10,
                smoothing_method: str = "spline",
                smoothing_level: float = 0.1,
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
        smoothing_method : str
            "spline" | "gaussian" | "savgol" | "moving_average"
        smoothing_level : float
            Smoothing parameter (meaning depends on method)
        x_clustering_power : float
            Power for non-uniform x sampling (clusters points near nose)
            1.0 = uniform, 2.0 = quadratic (default), 3.0 = cubic (more clustering)
        verbose : bool
            Print diagnostics
        """
        self.iso_file = Path(isosurface_file)
        self.x_end = x_end
        self.z_tol = z_tolerance
        self.smooth_method = smoothing_method
        self.smooth_level = smoothing_level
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
    
    def _decimate_data(self, factor: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Decimate raw data to reduce noise.
        
        Takes every `factor`-th point, keeping first and last.
        
        Parameters
        ----------
        factor : int
            Decimation factor (keep 1 in every N points)
        
        Returns
        --------
        x_dec, y_dec : np.ndarray
            Decimated coordinates
        """
        if self.x_raw is None:
            raise RuntimeError("Call extract_raw() first")
        
        if factor <= 1:
            return self.x_raw.copy(), self.y_raw.copy()
        
        # Always keep first and last
        indices = np.concatenate([
            np.arange(0, len(self.x_raw), factor),
            [len(self.x_raw) - 1]
        ])
        indices = np.unique(indices)
        
        return self.x_raw[indices], self.y_raw[indices]
    
    def _apply_weighted_moving_average(self, 
                                    x: np.ndarray, 
                                    y: np.ndarray,
                                    window_size_m: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply weighted moving average smoothing to shock curve.
        
        Mirrors points at boundaries (reflected about endpoints) to create
        extrapolated data, applies linear weighted moving average with 
        index-based distance metric, then trims back to original extent.
        
        Parameters
        ----------
        x, y : np.ndarray
            Shock curve coordinates (sorted by x)
        window_size_m : float
            Window size in meters for averaging
        
        Returns
        -------
        x_smooth, y_smooth : np.ndarray
            Smoothed coordinates, same length as input
        """
        n_pts = len(x)
        
        # ─────────────────────────────────────────────────────────────────────
        # Step 1: Calculate window size in points
        # ─────────────────────────────────────────────────────────────────────
        
        avg_spacing = (x[-1] - x[0]) / (n_pts - 1)
        n_window = max(1, int(np.ceil(window_size_m / avg_spacing)))
        
        if self.verbose:
            print(f"  Weighted moving average:")
            print(f"    Window size (m): {window_size_m:.6f}")
            print(f"    Avg spacing (m): {avg_spacing:.6f}")
            print(f"    Window (points): {n_window}")
        
        # ─────────────────────────────────────────────────────────────────────
        # Step 2: Mirror points at start (reflected about first point)
        # ─────────────────────────────────────────────────────────────────────
        
        x_before = np.zeros(n_window)
        y_before = np.zeros(n_window)
        for i in range(n_window):
            # Mirror index: take from end of first n_window points, going backward
            mirror_idx = n_window - 1 - i
            # Reflect point about first endpoint (x[0], y[0])
            x_before[i] = 2 * x[0] - x[mirror_idx]
            y_before[i] = 2 * y[0] - y[mirror_idx]
        
        # ─────────────────────────────────────────────────────────────────────
        # Step 3: Mirror points at end (reflected about last point)
        # ─────────────────────────────────────────────────────────────────────
        
        x_after = np.zeros(n_window)
        y_after = np.zeros(n_window)
        for i in range(n_window):
            # Mirror index: take from end of last n_window points, going backward
            mirror_idx = n_pts - n_window + i
            # Reflect point about last endpoint (x[-1], y[-1])
            x_after[i] = 2 * x[-1] - x[mirror_idx]
            y_after[i] = 2 * y[-1] - y[mirror_idx]
        
        if self.verbose:
            print(f"    Mirrored {n_window} points at each endpoint")
        
        # ─────────────────────────────────────────────────────────────────────
        # Step 4: Create extended arrays
        # ─────────────────────────────────────────────────────────────────────
        
        x_ext = np.concatenate([x_before, x, x_after])
        y_ext = np.concatenate([y_before, y, y_after])
        n_ext = len(x_ext)
        
        # ─────────────────────────────────────────────────────────────────────
        # Step 5: Apply weighted moving average to extended data
        # ─────────────────────────────────────────────────────────────────────
        
        x_smooth_ext = np.zeros(n_ext)
        y_smooth_ext = np.zeros(n_ext)
        
        for i in range(n_ext):
            # Determine window bounds (symmetric around i)
            i_start = max(0, i - n_window)
            i_end = min(n_ext, i + n_window + 1)
            
            # Weighted average for x
            weights_x = []
            values_x = []
            for j in range(i_start, i_end):
                d = abs(j - i)  # Index distance
                w = 1.0 - (d / n_window)  # Linear weight: 1 at center, 0 at edge
                weights_x.append(w)
                values_x.append(x_ext[j])
            
            x_smooth_ext[i] = np.average(values_x, weights=weights_x)
            
            # Weighted average for y
            weights_y = []
            values_y = []
            for j in range(i_start, i_end):
                d = abs(j - i)  # Index distance
                w = 1.0 - (d / n_window)  # Linear weight: 1 at center, 0 at edge
                weights_y.append(w)
                values_y.append(y_ext[j])
            
            y_smooth_ext[i] = np.average(values_y, weights=weights_y)
        
        # ─────────────────────────────────────────────────────────────────────
        # Step 6: Trim back to original extent
        # ─────────────────────────────────────────────────────────────────────
        
        x_smooth = x_smooth_ext[n_window : n_window + n_pts]
        y_smooth = y_smooth_ext[n_window : n_window + n_pts]
        
        if self.verbose:
            print(f"    Smoothing complete")
        
        return x_smooth, y_smooth
    
    def _smooth_data(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply smoothing filter to y values using selected method.
        
        Parameters
        ----------
        x, y : np.ndarray
            Input coordinates
        
        Returns
        -------
        x_smooth, y_smooth : np.ndarray
            Smoothed coordinates
        """
        if self.smooth_method == "gaussian":
            y_smooth = self._smooth_gaussian(y)
            return x, y_smooth
        
        elif self.smooth_method == "savgol":
            y_smooth = self._smooth_savgol(y)
            return x, y_smooth
        
        elif self.smooth_method == "spline":
            y_smooth = self._smooth_spline(x, y)
            return x, y_smooth
        
        elif self.smooth_method == "moving_average":
            x_smooth, y_smooth = self._apply_weighted_moving_average(x, y, 0.10 * self.x_end)
            return x_smooth, y_smooth
        
        else:
            raise ValueError(f"Unknown smoothing method: {self.smooth_method}")

    def _smooth_gaussian(self, y: np.ndarray) -> np.ndarray:
        """Gaussian filter smoothing."""
        from scipy.ndimage import gaussian_filter1d
        return gaussian_filter1d(y, sigma=self.smooth_level)

    def _smooth_savgol(self, y: np.ndarray) -> np.ndarray:
        """Savitzky-Golay filter smoothing."""
        from scipy.signal import savgol_filter
        # Window length as fraction of data
        window = int(len(y) * self.smooth_level)
        # Must be odd
        if window % 2 == 0:
            window += 1
        window = max(5, min(window, len(y)))
        polyorder = min(3, window - 1)
        return savgol_filter(y, window_length=window, polyorder=polyorder)

    def _smooth_spline(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Spline smoothing."""
        spline = UnivariateSpline(x, y, s=self.smooth_level * len(x), k=3)
        return spline(x)
    
    def create_smooth_curve(self,
                        decimate_factor: int = 5,
                        num_points: int = 200) -> SmoothedShockCurve:
        """
        Create smooth interpolant from raw shock data.
        
        Workflow:
            1. Decimate raw data to remove high-freq noise
            2. Apply selected smoothing method
            3. Create spline interpolant
            4. Extend curve to domain boundaries
            5. Sample num_points from smooth curve
        
        Parameters
        ----------
        decimate_factor : int
            Decimation factor (1 = no decimation)
        num_points : int
            Number of points to sample from smooth curve
        
        Returns
        --------
        result : SmoothedShockCurve
            Smooth curve with x_smooth, y_smooth, and spline interpolant
        """
        if self.x_raw is None:
            self.extract_raw()
        
        if self.verbose:
            print(f"\n--- Smoothing ---")
            print(f"  Method: {self.smooth_method}")
            if self.smooth_method != "moving_average":
                print(f"  Level: {self.smooth_level}")
        
        # Step 1: Decimate
        x_dec, y_dec = self._decimate_data(decimate_factor)
        if self.verbose:
            print(f"  Decimation factor: {decimate_factor}")
            print(f"  Points after decimation: {len(x_dec)}")
        
        # Step 2: Smooth
        x_smooth, y_smooth = self._smooth_data(x_dec, y_dec)
        
        # Step 3: Create spline on smoothed data
        spline = UnivariateSpline(x_smooth, y_smooth, s=0, k=3)
        if self.verbose:
            print(f"  Spline created (k=3)")
        
        # Step 4: Extend curve to domain boundaries
        # Extrapolate backward to y=0
        dx_start = x_smooth[1] - x_smooth[0]
        dy_start = y_smooth[1] - y_smooth[0]
        slope_start = dy_start / dx_start
        
        if y_smooth[0] > 0:
            x_at_y0 = x_smooth[0] - y_smooth[0] / slope_start
        else:
            x_at_y0 = x_smooth[0]
        
        # Extrapolate forward to x=x_end
        dx_end = x_smooth[-1] - x_smooth[-2]
        dy_end = y_smooth[-1] - y_smooth[-2]
        slope_end = dy_end / dx_end
        
        y_at_x_end = y_smooth[-1] + slope_end * (self.x_end - x_smooth[-1])
        
        if self.verbose:
            print(f"  Extended curve:")
            print(f"    Start: x={x_at_y0:.6f}, y=0 (from x={x_smooth[0]:.6f}, y={y_smooth[0]:.6f})")
            print(f"    End: x={self.x_end:.6f}, y={y_at_x_end:.6f}")
        
        # Step 5: Sample num_points from extended curve (with optional clustering at nose)
        if self.x_power == 1.0:
            # Uniform sampling
            x_eval = np.linspace(x_at_y0, self.x_end, num_points)
        else:
            # Non-uniform sampling: cluster points near nose using power law
            t = np.linspace(0, 1, num_points)
            x_eval = x_at_y0 + (self.x_end - x_at_y0) * t**self.x_power
            
            if self.verbose:
                print(f"  Non-uniform x sampling: power = {self.x_power}")

        y_eval = np.zeros_like(x_eval)
        
        # Interior points (use spline)
        mask_interior = (x_eval >= x_smooth[0]) & (x_eval <= x_smooth[-1])
        y_eval[mask_interior] = spline(x_eval[mask_interior])
        
        # Start extrapolation (before x_smooth[0])
        mask_start = x_eval < x_smooth[0]
        y_eval[mask_start] = y_smooth[0] + slope_start * (x_eval[mask_start] - x_smooth[0])
        
        # End extrapolation (after x_smooth[-1])
        mask_end = x_eval > x_smooth[-1]
        y_eval[mask_end] = y_smooth[-1] + slope_end * (x_eval[mask_end] - x_smooth[-1])
        
        # Force first point to y=0
        y_eval[0] = 0.0
        
        if self.verbose:
            print(f"  Sampled {num_points} points from smooth curve")
            print(f"  Final x range: {x_eval.min():.6f} to {x_eval.max():.6f}")
            print(f"  Final y range: {y_eval.min():.6f} to {y_eval.max():.6f}")
        
        # Create final spline on extended, sampled data
        spline_final = UnivariateSpline(x_eval, y_eval, s=0, k=3)
        
        return SmoothedShockCurve(
            x_raw=self.x_raw,
            y_raw=self.y_raw,
            x_smooth=x_eval,
            y_smooth=y_eval,
            spline=spline_final,
        )
    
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
        
        # Raw vs smoothed
        ax1.scatter(self.x_raw, self.y_raw, s=10, alpha=0.5, label='Raw data')
        ax1.plot(smooth_result.x_smooth, smooth_result.y_smooth, 'r-', lw=2, label='Smooth curve')
        ax1.set_xlabel('x  (m)', fontweight='bold')
        ax1.set_ylabel('y  (m)', fontweight='bold')
        ax1.set_title('Shock Curve: Raw vs Smoothed', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Zoomed view near boundary
        ax2.scatter(self.x_raw, self.y_raw, s=10, alpha=0.5, label='Raw data')
        ax2.plot(smooth_result.x_smooth, smooth_result.y_smooth, 'r-', lw=2, label='Smooth curve')
        ax2.plot(smooth_result.x_smooth[0], smooth_result.y_smooth[0], 'go', markersize=8, label='Start (y=0)')
        ax2.plot(smooth_result.x_smooth[-1], smooth_result.y_smooth[-1], 'mo', markersize=8, label='End (x=x_end)')
        ax2.set_xlabel('x  (m)', fontweight='bold')
        ax2.set_ylabel('y  (m)', fontweight='bold')
        ax2.set_title('Shock Curve: Detailed View', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        return fig