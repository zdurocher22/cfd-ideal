# scripts/orchestration/case_builder.py

from pathlib import Path
from typing import Optional
import json
import shutil

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from models.case_seed import CaseSeed
from gridgen.shock.extractor import MachIsosurfaceExtractor
from gridgen.shock.curve_2d import ShockCurve2DExtractor
from gridgen.grid_builder import PointwiseGridBuilder, GridGenerationResult
from templating.input_generator import InputGenerator


class CaseBuilder:
    """
    Orchestrates entire pre-processing workflow.
    
    Pipeline:
      1. Create directories
      2. Copy seed → case directory
      3. Extract shock from inviscid run (if enabled and fvs.dat provided)
      4. Estimate first cell height using the user-specified value
      5. Generate Pointwise grid
      6. Generate input.inp
    """
    
    def __init__(self, seed_yaml: Path):
        """
        Initialize case builder.
        
        Parameters
        ----------
        seed_yaml : Path
            Path to case seed YAML file
        """
        self.seed_yaml = Path(seed_yaml).resolve()
        self.verbose = True
        # Load and validate seed
        self.seed = CaseSeed.from_yaml(self.seed_yaml)
        
        # Validate seed
        errors = self.seed.validate()
        if errors:
            error_msg = "\n".join(f"  {k}: {v}" for k, v in errors.items())
            raise ValueError(f"Invalid case seed:\n{error_msg}")
        
        # Setup directories from YAML
        self.case_dir = Path(self.seed.output_directory).resolve()
        self.grid_dir = self.case_dir / "grid"
        
        # Get reference case directory path (optional)
        ref_case_str = self.seed.solver.reference_case_path or self.seed.solver.fvs_path
        if ref_case_str:
            ref_case_path = Path(ref_case_str).resolve()
            if ref_case_path.is_file():
                ref_case_path = ref_case_path.parent
            self.reference_case_path = ref_case_path
            self.fvs_path = self.reference_case_path / "fvs.dat"
        else:
            self.reference_case_path = None
            self.fvs_path = None
        
        # Grid generation result
        self.grid_result: Optional[GridGenerationResult] = None
        
        print(f"\n{'='*70}")
        print(f"  Case Builder: {self.seed.case_name}")
        print(f"  Output: {self.case_dir}")
        print(f"{'='*70}")
    
    def build(self, skip_stages: Optional[list] = None) -> Path:
        """
        Execute full pre-processing pipeline.
        
        Parameters
        ----------
        skip_stages : list, optional
            Skip certain stages: ["shock", "sizing", "pointwise", "input"]
        
        Returns
        -------
        Path
            Path to completed case directory
        """
        skip_stages = skip_stages or []
        
        try:
            # Stage 0: Pre-flight checks
            self._pre_flight_checks()
            
            # Stage 1: Create directories
            self._create_directories()
            
            # Stage 2: Copy seed
            self._copy_seed()
            # also copy case scripts for use on remote HPC
            self._copy_case_scripts()

            # Stage 3: Extract shock (if enabled and fvs.dat available)
            if "shock" not in skip_stages and self.fvs_path:
                self._extract_shock()
            
            # Stage 4: Estimate grid sizing using the user-specified first cell height
            if "sizing" not in skip_stages:
                self._estimate_grid_sizing()
            
            # Stage 5: Pointwise grid
            if "pointwise" not in skip_stages:
                self._generate_pointwise_grid()
            
            # Stage 6: Input file
            if "input" not in skip_stages:
                self._generate_input_file()
            
            print(f"\n{'='*70}")
            print(f"  ✓ Case ready: {self.case_dir}")
            print(f"{'='*70}\n")
            
            return self.case_dir
        
        except Exception as e:
            print(f"\n✗ Build failed: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _pre_flight_checks(self):
        """Validate configuration before building"""
        print("\n[Pre-flight Checks]")
        
        # Check case directory parent is writable
        try:
            self.case_dir.parent.mkdir(parents=True, exist_ok=True)
        except PermissionError:
            raise PermissionError(f"Cannot write to {self.case_dir.parent}")
        
        # Check reference case directory and fvs.dat if provided
        if self.reference_case_path:
            if not self.reference_case_path.exists():
                print(f"  ⚠ reference_case_path not found: {self.reference_case_path}")
                print(f"    Shock extraction will be skipped")
                self.reference_case_path = None
                self.fvs_path = None
            elif not self.fvs_path.exists():
                print(f"  ⚠ fvs.dat not found in reference_case_path: {self.fvs_path}")
                print(f"    Shock extraction will be skipped")
                self.fvs_path = None
            else:
                print(f"  ✓ reference case path found: {self.reference_case_path}")
                print(f"  ✓ fvs.dat found: {self.fvs_path.name}")
        else:
            print(f"  ⚠ No reference_case_path specified (shock extraction will be skipped)")
        
        print("  ✓ Pre-flight checks passed")
    
    def _create_directories(self):
        """Create case and grid directories"""
        print(f"\n[1/7] Create directories")
        
        self.case_dir.mkdir(parents=True, exist_ok=True)
        self.grid_dir.mkdir(exist_ok=True)
        
        print(f"  ✓ {self.case_dir}")
    
    def _copy_seed(self):
        """Copy seed YAML to case directory"""
        print(f"\n[2/7] Copy seed")
        
        seed_dest = self.case_dir / "case_seed.yaml"
        shutil.copy(self.seed_yaml, seed_dest)
        
        print(f"  ✓ {seed_dest.name}")
    
    def _copy_case_scripts(self):
        """Copy specific case scripts to case directory"""
        print(f"\n[2b/7] Copy case scripts")
        
        # Source directory: cfd_locl/run_seeds/case_scripts
        seed_parent = self.seed_yaml.parent
        case_scripts_src = seed_parent / "case_scripts"
        
        if not case_scripts_src.exists():
            print(f"  ⚠ case_scripts directory not found")
            return
        
        # Files to copy
        files_to_copy = [
            "post.scr",
            "sendit.sh",
            "run_postpar.sh",
            "run_prepar.sh",
            "config.yaml"
        ]
        
        # Copy each file
        copied = 0
        for filename in files_to_copy:
            src = case_scripts_src / filename
            if src.exists():
                dest = self.case_dir / filename
                shutil.copy2(src, dest)
                if self.verbose:
                    print(f"  ✓ {filename}")
                copied += 1
            else:
                if self.verbose:
                    print(f"  ⚠ {filename} not found (skipping)")
        
        if copied > 0:
            print(f"  ✓ Copied {copied} case scripts")

    def _extract_shock(self):
        """Extract shock location"""
        print(f"\n[3/7] Extract shock isosurface")
        
        # Step 1: Extract Mach isosurface
        mach_value = self.seed.freestream_conditions.mach_number / 2.0
        print(f"  Mach isosurface value: {mach_value:.2f}")
        
        extractor = MachIsosurfaceExtractor(
            fvs_path=self.fvs_path,
            output_dir=self.grid_dir,
            mach_value=mach_value
        )
        iso_file = extractor.extract()
        
        # Step 2: Extract 2D curve at z=0
        curve_extractor = ShockCurve2DExtractor(
            isosurface_file=iso_file,
            x_end=self.seed.geometry.total_length_m,
            z_tolerance=1e-10,
            x_clustering_power=2.0,
            verbose=True,
            prevent_negative_coefficients=self.seed.grid_sizing.prevent_negative_coefficients
        )
        
        # Extract raw
        x_raw, y_raw = curve_extractor.extract_raw()
        
        # Create smooth curve
        smooth_result = curve_extractor.create_smooth_curve(
            num_points=500
        )
        
        # Save
        shock_curve_path = smooth_result.save_csv(self.grid_dir / "shock_curve_2d.csv")
        
        # Plot raw and smoothed curves
        self._plot_shock_curves(x_raw, y_raw, smooth_result, self.grid_dir)
        
        print(f"  ✓ Shock extraction complete")

    def _plot_shock_curves(self, x_raw, y_raw, smooth_result, output_dir):
        """
        Plot raw shock curve (points) and smoothed curve (line) overlaid.
        
        Parameters
        ----------
        x_raw : array-like
            Raw shock x coordinates
        y_raw : array-like
            Raw shock y coordinates
        smooth_result : SmoothedShockCurve
            Smooth curve result with x_smooth and y_smooth attributes
        output_dir : Path
            Directory to save plot
        """
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Plot raw shock curve as points (no line)
            ax.plot(x_raw, y_raw, 'o', markersize=4, label='Raw shock', alpha=0.6)
            
            # Plot smoothed curve as line (no markers)
            ax.plot(smooth_result.x_smooth, smooth_result.y_smooth, '-', linewidth=2, label='Smoothed shock')
            
            # Add fit coefficients to plot text
            textstr = f'Fit: $y = a_0 x + a_1(x-x_0)^{{1/2}} + a_2(x-x_0)^{{1/3}} + a_3(x-x_0)^{{1/4}} + a_4(x-x_0)^{{1/5}}$\n'
            textstr += f'$a_0$ = {smooth_result.a0:.3e}\n'
            textstr += f'$a_1$ = {smooth_result.a1:.3e}\n'
            textstr += f'$a_2$ = {smooth_result.a2:.3e}\n'
            textstr += f'$a_3$ = {smooth_result.a3:.3e}\n'
            textstr += f'$a_4$ = {smooth_result.a4:.3e}\n'
            textstr += f'RMS error = {smooth_result.rms_error:.3e}'
            ax.text(0.98, 0.02, textstr, transform=ax.transAxes, fontsize=9,
                   verticalalignment='bottom', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax.set_xlabel('x (m)', fontsize=11)
            ax.set_ylabel('y (m)', fontsize=11)
            ax.set_title('Shock Curve: Raw vs Smoothed', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=10)
            
            plot_path = output_dir / 'shock_curve_comparison.png'
            output_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(plot_path), dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            print(f"  ✓ Shock curve plot saved: {plot_path.name}")
        
        except Exception as e:
            print(f"  ⚠ Could not create shock curve plot: {e}")
    
    def _estimate_grid_sizing(self):
        """Save first-cell height from configuration"""
        print(f"\n[4/6] Estimate grid sizing")
        
        first_cell_height_m = self.seed.grid_sizing.user_first_cell_height_m
        
        pred_dims = {
            "method": self.seed.grid_sizing.first_cell_height_method,
            "first_cell_height_m": first_cell_height_m,
            "yplus": None,
            "reynolds_x": None,
            "skin_friction_coeff": None,
            "friction_velocity_ms": None,
            "reference_temperature_ratio": None,
        }
        
        pred_path = self.grid_dir / "predicted_dims.json"
        with open(pred_path, 'w') as f:
            json.dump(pred_dims, f, indent=2)
        
        print(f"  ✓ Grid sizing saved → {pred_path.name}")
    
    def _generate_pointwise_grid(self):
        """[Step 5/6] Generate Pointwise grid"""
        print(f"\n[5/6] Generate Pointwise grid")
        
        try:
            builder = PointwiseGridBuilder(
                seed=self.seed,
                case_dir=self.case_dir,
                grid_dir=self.grid_dir,
                verbose=True
            )
            result = builder.generate()
            
            if result.success:
                print(f"  ✓ Grid generated successfully")
                print(f"    CAS: {result.cas_file.name}")
                print(f"    PW:  {result.pw_file.name}")
            else:
                print(f"  ⚠ Grid generation failed (case build continues)")
                if result.error_message:
                    print(f"     Error: {result.error_message}")
            
            self.grid_result = result
        
        except Exception as e:
            print(f"  ⚠ Unexpected error in grid generation: {e}")
            self.grid_result = GridGenerationResult(
                success=False,
                error_message=str(e)
            )
    
    def _generate_input_file(self):
        """[Step 6/6] Generate input.inp from template"""
        print(f"\n[6/6] Generate input.inp")
        
        generator = InputGenerator(self.seed)
        input_path = self.case_dir / "input.inp"
        generator.save(input_path)
        
        print(f"  ✓ {input_path.name}")
    
    def _populate_atmosphere(self):
        """
        Fill in freestream temperature and pressure using atmospheric model.
        
        Currently uses simple standard atmosphere approximation.
        TODO: Integrate NRLMSISE-00 or other atmospheric model
        """
        print(f"  Populating atmosphere properties...")
        
        try:
            from core.atmosphere.nrlmsise00_wrapper import get_atmosphere_properties
            
            props = get_atmosphere_properties(
                altitude_m=self.seed.freestream_conditions.altitude_m
            )
            self.seed.freestream_conditions.temperature_k = props['temperature_k']
            self.seed.freestream_conditions.pressure_pa = props['pressure_pa']
            self.seed.freestream_conditions.velocity_ms = props['velocity_ms']
            
            print(f"    T∞ = {props['temperature_k']:.2f} K")
            print(f"    P∞ = {props['pressure_pa']:.2f} Pa")
            
        except ImportError:
            # Fallback: simple standard atmosphere
            print(f"    Using simple standard atmosphere (NRLMSISE-00 not available)")
            temp_isa = 288.15 - 0.0065 * self.seed.freestream_conditions.altitude_m
            pres_isa = 101325 * (1 - 0.0065 * self.seed.freestream_conditions.altitude_m / 288.15) ** 5.255
            
            self.seed.freestream_conditions.temperature_k = temp_isa
            self.seed.freestream_conditions.pressure_pa = pres_isa
            
            print(f"    T∞ = {temp_isa:.2f} K (ISA)")
            print(f"    P∞ = {pres_isa:.2f} Pa (ISA)")


# Usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Build CFD case from seed YAML"
    )
    parser.add_argument(
        "case_seed",
        type=Path,
        help="Path to case_seed.yaml"
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        default=[],
        choices=["shock", "sizing", "pointwise", "input"],
        help="Stages to skip"
    )

    args = parser.parse_args()
    builder = CaseBuilder(args.case_seed)
    case_dir = builder.build(skip_stages=args.skip)