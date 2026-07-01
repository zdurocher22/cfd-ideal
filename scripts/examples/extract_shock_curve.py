# scripts/examples/extract_shock_curve.py

"""
Example: Extract and smooth shock curve from inviscid CFD run.

Usage:
    python extract_shock_curve.py \
        --fvs us3d_outputs/fvs.dat \
        --output grid/ \
        --mach 23.9 \
        --plot
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gridgen.shock import (
    MachIsosurfaceExtractor,
    ShockCurve2DExtractor,
)


def main():
    parser = argparse.ArgumentParser(
        description="Extract and smooth shock curve from inviscid CFD"
    )
    parser.add_argument("--fvs", type=Path, required=True,
                       help="Path to fvs.dat")
    parser.add_argument("--output", type=Path, default=Path("grid/"),
                       help="Output directory")
    parser.add_argument("--mach", type=float, default=None,
                       help="Reference Mach (for isosurface value). "
                            "If None, use M_max/2")
    parser.add_argument("--z-tol", type=float, default=1e-10,
                       help="Tolerance for z=0 plane filtering")
    parser.add_argument("--decimate", type=int, default=1,
                       help="Decimation factor for smoothing")
    parser.add_argument("--num-points", type=int, default=100,
                       help="Number of points to sample from smooth curve")
    parser.add_argument("--smooth-method", choices=["spline", "gaussian", "savgol", "moving_average"],
                       default="spline",
                       help="Smoothing method")
    parser.add_argument("--smooth-level", type=float, default=0.1,
                       help="Smoothing level (method-dependent)")
    parser.add_argument("--plot", action="store_true",
                       help="Generate comparison plot")
    parser.add_argument("--x-power", type=float, default=1.0,
                   help="Power for non-uniform x sampling "
                        "(1.0=uniform, 2.0=quadratic, 3.0=cubic). "
                        "Higher values cluster points near nose.")

    args = parser.parse_args()
    
    # Validate
    if not args.fvs.exists():
        print(f"Error: {args.fvs} not found")
        sys.exit(1)
    
    args.output.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"  Shock Curve Extraction & Smoothing")
    print(f"{'='*70}\n")
    
    # Step 1: Extract isosurface
    print(f"Step 1: Extract Mach isosurface")
    print(f"  fvs.dat: {args.fvs}")
    
    if args.mach is None:
        mach_value = 23.9 / 2
        print(f"  Mach value: {mach_value:.1f} (using M_max/2)")
    else:
        mach_value = args.mach
        print(f"  Mach value: {mach_value:.1f}")
    
    iso_extractor = MachIsosurfaceExtractor(
        fvs_path=args.fvs,
        output_dir=args.output,
        mach_value=mach_value
    )
    iso_file = iso_extractor.extract()
    
    # Step 2: Extract raw data first (to determine x_end)
    print(f"\nStep 2: Extract raw 2D curve at z=0")
    
    curve_extractor = ShockCurve2DExtractor(
        isosurface_file=iso_file,
        x_end=1.0,  # Temporary placeholder
        z_tolerance=args.z_tol,
        smoothing_method=args.smooth_method,
        smoothing_level=args.smooth_level,
        x_clustering_power=args.x_power,  # ← Add this
        verbose=True
    )
    
    # Extract raw data
    x_raw, y_raw = curve_extractor.extract_raw()

    # Update x_end to use maximum x from data
    x_end = x_raw.max()
    curve_extractor.x_end = x_end

    print(f"\n  Using x_end = {x_end:.6f} m (maximum x from data)")
    
    # Step 3: Smooth curve with correct x_end
    print(f"\nStep 3: Apply smoothing and extend curve")
    print(f"  Smoothing method: {args.smooth_method}")
    print(f"  Smoothing level: {args.smooth_level}")
    
    smooth_result = curve_extractor.create_smooth_curve(
        decimate_factor=args.decimate,
        num_points=args.num_points
    )
    
    # Step 4: Save
    print(f"\nStep 4: Save results")
    csv_path = smooth_result.save_csv(args.output / "shock_curve_2d.csv")
    print(f"  ✓ Saved → {csv_path.name}")
    
    # Optional: Plot
    if args.plot:
        print(f"\nGenerating comparison plot...")
        fig = curve_extractor.plot_comparison(smooth_result)
        plot_path = args.output / "shock_curve_comparison.png"
        fig.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved → {plot_path.name}")
        
        import matplotlib.pyplot as plt
        plt.show()
    
    print(f"\n{'='*70}")
    print(f"  ✓ Shock curve extraction complete")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()