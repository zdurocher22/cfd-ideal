# scripts/gridgen/grid_builder.py

"""
Pointwise grid generation for RAM-C and similar hypersonic vehicles.
Matches the geometry creation approach from structured_shock_viscous.py
"""

import math
import json
import sys
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass, asdict, field
from datetime import datetime
from scipy.optimize import fsolve, brentq
import csv

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pointwise import GlyphClient
from pointwise.glyphapi import *
from gridgen.boundary_layer.wvars_reader import WvarsReader
from models.case_seed import CaseSeed

def compute_growth_parameter(y0, n_cells, BLT):
    """
    Compute boundary layer mesh growth parameter robustly.
    Returns: Growth parameter
    """
    
    def equation(a):
        if abs(a - 1.0) < 1e-10:
            return n_cells * y0 - BLT
        return y0 * (1 - a**n_cells) / (1 - a) - BLT
    
    # Estimate required growth ratio
    # Rough estimate: a^(n_cells/2) ~ BLT / y0
    ratio_estimate = BLT / y0
    a_estimate = ratio_estimate ** (1 / n_cells)
    
    # Bracket the solution
    a_min = 1.01
    a_max = 2.0
    
    # Use brentq for robust bracketed solver
    try:
        a_solution = brentq(equation, a_min, a_max, xtol=1e-12)
        print(f'Solution found: a = {a_solution:.10f}')
        return a_solution
    except ValueError as e:
        print(f'Bracketed solver failed: {e}')
        print('Trying unbounded solver...')
        
        # Fallback to unbounded solver
        a_solution = fsolve(equation, a_estimate)[0]
        
        # Validate
        residual = abs(equation(a_solution))
        print(f'Unbounded solver: a = {a_solution:.10f}, residual = {residual:.2e}')
        
        if residual > 1e-6:
            raise ValueError(
                f'Could not solve for growth parameter. '
                f'y0={y0}, n_cells={n_cells}, BLT={BLT}'
            )
        
        return a_solution

@dataclass
class GridGenerationResult:
    """Result from PointwiseGridBuilder.generate()"""
    success: bool
    cas_file: Optional[Path] = None
    pw_file: Optional[Path] = None
    total_cells: Optional[int] = None
    total_nodes: Optional[int] = None
    y_plus_achieved: Optional[float] = None
    first_cell_height_m: Optional[float] = None
    error_message: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        d = asdict(self)
        if self.cas_file:
            d['cas_file'] = str(self.cas_file)
        if self.pw_file:
            d['pw_file'] = str(self.pw_file)
        return d
    
    def save_report(self, filepath: Path):
        """Save as JSON report"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

class PointwiseGridBuilder:
    """Generate 3D Pointwise mesh for RAM-C hypersonic vehicles."""
    
    def __init__(self, 
                 seed: CaseSeed, 
                 case_dir: Path, 
                 grid_dir: Path,
                 verbose: bool = True):
        """Initialize builder"""
        self.seed = seed
        self.case_dir = Path(case_dir)
        self.grid_dir = Path(grid_dir)
        self.verbose = verbose
        
        # Pointwise connection
        self.pw = None
        self.glf = None
        
        # Grid data
        self.shock_points: List[Tuple[float, float, float]] = []
        self.selected_shock_points: List[Tuple[float, float, float]] = []
        self.first_cell_height_m: Optional[float] = None
        self.blt_start: Optional[float] = None
        self.blt_end: Optional[float] = None
        self.bl_resize: float = seed.grid_sizing.bl_resize
        self.shock_scale_x: float = 1.0
        self.shock_scale_y: float = 1.0
        self.shock_scale_z: float = 1.0
        
        # Connectors and domains
        self.connectors = {}
        self.domains = {}
        self.block = None
    
    def _save_metrics_report(self, output_dir: Path, metrics: Dict):
        """Save grid quality metrics to YAML report"""
        try:
            import yaml
            
            report_path = Path(output_dir) / "grid_metrics.yaml"
            
            report = {
                'timestamp': datetime.now().isoformat(),
                'case_seed': {
                    'geometry': {
                        'total_length_m': self.seed.geometry.total_length_m,
                        'nose_radius_m': self.seed.geometry.nose_radius_m,
                        'cone_angle_deg': self.seed.geometry.cone_angle_deg,
                    },

                    'grid_sizing': vars(self.seed.grid_sizing),

                    'physics': {
                        'ivisc': self.seed.physics.ivisc,
                    },
                },
                'grid_quality_metrics': {
                    'quad_cell_count': metrics['quad_cell_count'],
                    'skew_equiangle_max': metrics['skew_equiangle_max'],
                    'area_ratio_max': metrics['area_ratio_max'],
                    'aspect_ratio_max': metrics['aspect_ratio_max'],
                    'first_cell_height_m': metrics['first_cell_height_m'],
                },
                'shock_scaling': {
                    'scale_x': self.shock_scale_x,
                    'scale_y': self.shock_scale_y,
                    'scale_z': self.shock_scale_z,
                }
            }
            
            with open(report_path, 'w') as f:
                yaml.dump(report, f, default_flow_style=False, sort_keys=False)

        finally:
            print("saved grid metrics")

    def generate(self) -> GridGenerationResult:
        """Execute full grid generation pipeline"""
        try:
            self._setup_pointwise()
            self._load_inputs()
            # self._validate_inputs()
            self._calculate_grid_parameters()
            self._build_RAMC_connectors()
            self._build_shock_connector()
            self._build_BL_connector()
            self._build_scaled_shock_connectors()
            self._build_sym_and_outflow_connectors()
            self._set_dimension_and_spacing()
            self._build_domains()
            # self._smooth_firstpass()
            self._save_grid_2D()

            # ===== NEW: Extract metrics from 2D domains =====
            metrics = self._extract_grid_quality_metrics()

            self._extrude_to_3d()

            self._assign_boundary_conditions()

            cas_path, pw_path = self._export_grid()
            result = GridGenerationResult(
                success=True,
                cas_file=cas_path,
                pw_file=pw_path,
                total_cells=metrics['quad_cell_count'],
                total_nodes=None,  # Can add if needed
                y_plus_achieved=None,  # Different metric
                first_cell_height_m=self.first_cell_height_m,
            )
            
            # ===== NEW: Save metrics to YAML =====
            self._save_metrics_report(cas_path.parent, metrics)
            
            return result
        
        finally:
            self._cleanup()
    
    # ─────────────────────────────────────────────────────────────────────
    # PRIVATE METHODS
    # ─────────────────────────────────────────────────────────────────────
    
    def _setup_pointwise(self):
        """Initialize Pointwise in batch mode"""
        self._print_step(1, "Setup Pointwise")
        
        def echo(line):
            if self.verbose:
                print(f"  [PW] {line}", end='')
        
        self.glf = GlyphClient(port=0,callback=echo)
        self.glf.connect()
        self.pw = self.glf.get_glyphapi()
        
        self.pw.Database._setVerbosity("Errors")
        self.pw.Application._setVerbosity("Errors")
        self.pw.Application.setUndoMaximumLevels(10)
        self.pw.Application.reset()
        self.pw.Application.markUndoLevel("Journal Reset")
        self.pw.Application.setCAESolver(("ANSYS", "Fluent"), 3)
    
    def _load_inputs(self):
        """Load shock curve and first cell height"""
        self._print_step(2, "Load inputs")
        
        # Load shock curve
        shock_csv = self.grid_dir / "shock_curve_2d.csv"
        self._print_step(2, f"{shock_csv}")
        if not shock_csv.exists():
            raise FileNotFoundError(f"Shock curve not found: {shock_csv}")
        
        self.shock_points = []
        with open(shock_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                x = float(row['x'])
                y = float(row['y'])
                z = float(row.get('z', 0.0))
                self.shock_points.append((x, y, z))
        
        # Trim shock data to x ≤ RAMC_L
        RAMC_L = self.seed.geometry.total_length_m
        original_count = len(self.shock_points)
        self.shock_points = [pt for pt in self.shock_points if pt[0] <= RAMC_L]
        trimmed_count = original_count - len(self.shock_points)
        
        if trimmed_count > 0 and self.verbose:
            print(f"  Trimmed {trimmed_count} points with x > {RAMC_L} m")
            print(f"  Remaining points: {len(self.shock_points)}")
        
        # ===== NEW: Extrapolate shock to exactly x = RAMC_L =====
        x_last = self.shock_points[-1][0]
        if x_last < RAMC_L:
            
            # Linear extrapolation from last two points
            if len(self.shock_points) >= 2:
                x1, y1, z1 = self.shock_points[-2]
                x2, y2, z2 = self.shock_points[-1]
                
                # Slope at end
                slope_y = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else 0
                
                # Extrapolate y to RAMC_L
                y_extrapolated = y2 + slope_y * (RAMC_L - x2)
                
                # Append extrapolated point
                self.shock_points.append((RAMC_L, y_extrapolated, z2))
        
        # Load first cell height
        dims_json = self.grid_dir / "predicted_dims.json"
        if dims_json.exists():
            with open(dims_json, 'r') as f:
                dims_data = json.load(f)
            self.first_cell_height_m = dims_data.get('first_cell_height_m', 0.0001)

        else:
            self.first_cell_height_m = 0.0001

        # Load boundary layer thickness from wvars.dat if available
        wvars_path = None
        ref_case_str = getattr(self.seed.solver, 'reference_case_path', '') or getattr(self.seed.solver, 'fvs_path', '')
        if ref_case_str:
            ref_case_path = Path(ref_case_str).resolve()
            if ref_case_path.is_file():
                ref_case_path = ref_case_path.parent
            candidate = ref_case_path / "wvars.dat"
            if candidate.exists():
                wvars_path = candidate

        if wvars_path is None:
            wvars_candidates = [
                self.case_dir.parent / "us3d_outputs" / "wvars.dat",
                Path.cwd() / "us3d_outputs" / "wvars.dat",
                Path.cwd() / "wvars.dat",
            ]
            for candidate in wvars_candidates:
                if candidate.exists():
                    wvars_path = candidate
                    break

        if wvars_path is not None:
            try:
                wvars_reader = WvarsReader(wvars_path, verbose=self.verbose)
                wvars_data = wvars_reader.read_and_sort()
                if 'delta' in wvars_data and len(wvars_data['delta']) >= 2:
                    self.blt_start = float(wvars_data['delta'][0])
                    self.blt_end = float(wvars_data['delta'][-1])
                else:
                    if self.verbose:
                        print("  ⚠ delta not found or insufficient points in wvars.dat")
            except Exception as e:
                if self.verbose:
                    print(f"  ⚠ Could not read wvars.dat: {e}")
        else:
            if self.verbose:
                print("  ⚠ wvars.dat not found in standard locations, skipping BLT load")

    def _validate_inputs(self):
        """Validate inputs"""
        self._print_step(3, "Validate inputs")
        
        if len(self.shock_points) < 2:
            raise ValueError(f"Shock curve has {len(self.shock_points)} points (need ≥2)")
        
        if self.seed.grid_sizing.push_ratio <= 0:
            raise ValueError(f"push_ratio must be > 0, got {self.seed.grid_sizing.push_ratio}")

    def _calculate_grid_parameters(self):
        print("\n calculating grid parameters \n")
        grid_seed = self.seed.grid_sizing

        # Key values
        RAMC_L = self.seed.geometry.total_length_m
        RAMC_R = self.seed.geometry.nose_radius_m
        RAMC_ANGLE = math.radians(self.seed.geometry.cone_angle_deg)  # convert cone angle to radians
        shock_offset_outward_x = grid_seed.shock_offset_out_x
        shock_x_y_scale = grid_seed.shock_x_y_scale
        shock_offset_inwards_x_factor = grid_seed.shock_offset_in_x_factor
        first_grid_height_start = grid_seed.user_first_cell_height_m
        self.first_cell_height_m = first_grid_height_start
        self.shock_spacing_start = grid_seed.shock_spacing_start
        self.nose_spacing_wall = grid_seed.nose_spacing_wall
        RAMC_BASE = (RAMC_R * math.cos(RAMC_ANGLE) + math.tan(RAMC_ANGLE) * (RAMC_L - RAMC_R * (1 - math.sin(RAMC_ANGLE))))

        self.x_shock = abs(self.shock_points[0][0])     # x distance from nose to shock
        self.y_shock = self.shock_points[-1][1]         # y value of shock at tail

        # === Scaling factors used in creating connector geometry ===
        bl_to_shock_x = abs(self.x_shock - self.blt_start)

        shock_offset_inward_x = shock_offset_inwards_x_factor * bl_to_shock_x
        shock_offset_inward_y = shock_x_y_scale*shock_offset_inward_x

        shock_offset_outward_y = shock_x_y_scale*shock_offset_outward_x

        self.bl_push_factor_x = 1 + self.bl_resize*self.blt_start / RAMC_L
        self.bl_push_factor_y = 1 + self.bl_resize*self.blt_end / RAMC_BASE

        self.shock_push_factor_x = 1 + shock_offset_outward_x / (RAMC_L + self.x_shock)
        self.shock_push_factor_y = 1 + shock_offset_outward_y / self.y_shock

        self.shock_pull_factor_x = 1 - shock_offset_inward_x / (RAMC_L + self.x_shock)
        self.shock_pull_factor_y = 1 - shock_offset_inward_y / self.y_shock

        # === Spacing constraints for node distributions ===
        self.first_grid_height_end = first_grid_height_start*self.blt_end/self.blt_start
        self.shock_spacing_end = shock_x_y_scale*self.shock_spacing_start

        self.nose_spacing_BL = self.nose_spacing_wall * (1 + self.blt_start/RAMC_R)
        shock_adjustment = 1

        self.nose_spacing_shock_in = shock_adjustment * self.nose_spacing_wall * (1 + (self.x_shock-shock_offset_inward_x)/RAMC_R)
        self.nose_spacing_shock = shock_adjustment * self.nose_spacing_wall * (1 + self.x_shock/RAMC_R)
        self.nose_spacing_shock_out = shock_adjustment * self.nose_spacing_wall * (1 + (self.x_shock+shock_offset_outward_x)/RAMC_R)

        # === Calculate spacing at end of geometric distribution so that filler grid spacing can match ===
        DIM_BL = self.seed.grid_sizing.boundary_layer_dim
        BL_geometric_growth_param_nose = compute_growth_parameter(y0=self.first_cell_height_m, n_cells=DIM_BL-1, BLT=self.blt_start)
        BL_geometric_growth_param_tail = compute_growth_parameter(y0=self.first_grid_height_end, n_cells=DIM_BL-1, BLT=self.blt_end)

        self.first_filler_height_nose = BL_geometric_growth_param_nose**(DIM_BL-2)*self.first_cell_height_m
        self.first_filler_height_tail = BL_geometric_growth_param_tail**(DIM_BL-2)*self.first_grid_height_end


        DIM_SHOCK = self.seed.grid_sizing.shock_inner_dim
        shock_inner_geometric_growth_param_nose = compute_growth_parameter(y0=self.shock_spacing_start, n_cells=DIM_SHOCK-1, BLT=shock_offset_inward_x)
        shock_inner_geometric_growth_param_tail = compute_growth_parameter(y0=self.shock_spacing_end, n_cells=DIM_SHOCK-1, BLT=shock_offset_inward_y)

        self.last_filler_height_nose = shock_inner_geometric_growth_param_nose**(DIM_SHOCK-2)*self.shock_spacing_start
        self.last_filler_height_tail = shock_inner_geometric_growth_param_tail**(DIM_SHOCK-2)*self.shock_spacing_end

        # === Ensure 1st point in shock curve has y = 0 ===
        self.selected_shock_points = self.shock_points.copy()
        self.selected_shock_points[0] = (self.selected_shock_points[0][0], 0.0, self.selected_shock_points[0][2])

        # Ensure 2nd point in shock curve has same x value as 1st point (vertical line)
        self.selected_shock_points[1] = (self.selected_shock_points[0][0] ,self.selected_shock_points[1][1], self.selected_shock_points[1][2])

        # === Important points for connector geometry ===   
        # The origin 0,0,0 is at the nose of the RAMC vehicle      
        self.pt1  = (0,0,0)
        self.pt2  = (0-self.bl_resize*self.blt_start,0,0)
        self.pt3  = (0-self.x_shock+shock_offset_inward_x,0,0)
        self.pt4  = (0-self.x_shock,0,0)
        self.pt5  = (0-self.x_shock-shock_offset_outward_x,0,0)
        self.pt6  = (RAMC_L,self.y_shock+shock_offset_outward_y,0)
        self.pt7  = (RAMC_L,self.y_shock,0)
        self.pt8  = (RAMC_L,self.y_shock-shock_offset_inward_y,0)
        self.pt9  = (RAMC_L,RAMC_BASE+self.bl_resize*self.blt_end,0)
        self.pt10 = (RAMC_L,RAMC_BASE,0)
        self.pt11 = (RAMC_L,0,0)
        self.pt12 = (RAMC_R,0,0)
        self.pt13 = (RAMC_R*(1-math.sin(RAMC_ANGLE)),RAMC_R*math.cos(RAMC_ANGLE),0)

    def _build_RAMC_connectors(self):
        print("\n building RAMC shape \n")

        self.pw.Connector.setDefault("Dimension", 50)

        with self.pw.Application.begin("Create") as creator:
            # Centerline
            centerline_seg = self.pw.SegmentSpline()
            centerline_seg.addPoint(self.pt1)
            centerline_seg.addPoint(self.pt11)
            centerline_con = self.pw.Connector()
            centerline_con.addSegment(centerline_seg)
            centerline_con.calculateDimension()
            self.connectors['centerline'] = centerline_con
            centerline_con.setName("centerline")
            
            # Blunt nose
            bluntnose_seg = self.pw.SegmentCircle()
            bluntnose_seg.addPoint(self.pt1)
            bluntnose_seg.addPoint(self.pt12)
            bluntnose_seg.setEndAngle(81)
            bluntnose_seg.flipArc()
            bluntnose_con = self.pw.Connector()
            bluntnose_con.addSegment(bluntnose_seg)
            bluntnose_con.calculateDimension()
            self.connectors['bluntnose'] = bluntnose_con
            pt13 = bluntnose_seg.getPosition(1, arc=True)

            # Cone
            cone_seg = self.pw.SegmentSpline()
            cone_seg.addPoint(pt13)
            cone_seg.addPoint(self.pt10)
            cone_con = self.pw.Connector()
            cone_con.addSegment(cone_seg)
            cone_con.calculateDimension()
            self.connectors['cone'] = cone_con
            
            # Base
            base_seg = self.pw.SegmentSpline()
            base_seg.addPoint(self.pt10)
            base_seg.addPoint(self.pt11)
            base_con = self.pw.Connector()
            base_con.addSegment(base_seg)
            base_con.calculateDimension()
            self.connectors['base'] = base_con
            base_con.setName("RAMC_base")

        self.pw.Connector.join((self.connectors['bluntnose'], self.connectors['cone']))
        bluntnose_con.setName("RAMC_wall")

        self.pw.Display.resetView("-Z")

    def _build_shock_connector(self):
        print("\n building shock curve \n")

        self.pw.Connector.setDefault("Dimension", 50)
        
        # Create shock connector
        with self.pw.Application.begin("Create") as creator:
            shock_seg = self.pw.SegmentSpline()
            for pt in self.selected_shock_points:
                shock_seg.addPoint(pt)
            shock_con = self.pw.Connector()
            shock_con.addSegment(shock_seg)
            shock_con.calculateDimension()
            shock_con.setName("shock_connector")
            self.connectors['shock'] = shock_con
        
        self.pw.Display.resetView("-Z")

    def _build_BL_connector(self):
        print("\n building boundary layer edge \n")

        self.pw.Connector.setDefault("Dimension", 50)

        self.pw.Application.setClipboard(self.connectors['bluntnose'])
        with self.pw.Application.begin("Paste") as paste_mode:
            bl_con = paste_mode.getEntities()[0]
            bl_con.setName("boundary_layer")
            with self.pw.Application.begin("Modify", bl_con) as modify_mode:
                transform = Transform.scaling(
                    [self.bl_push_factor_x, self.bl_push_factor_y, 1],
                    anchor=self.pt11
                )
                self.pw.Entity.transform(transform, modify_mode.getEntities())
        self.connectors['boundary_layer'] = bl_con
        
        self.pw.Display.resetView("-Z")

    def _build_scaled_shock_connectors(self):
        print("\n building shock refinement zone \n")

        self.pw.Connector.setDefault("Dimension", 50)

        self.pw.Application.setClipboard(self.connectors['shock'])
        with self.pw.Application.begin("Paste") as paste_mode:
            shock_inner = paste_mode.getEntities()[0]
            shock_inner.setName("shock_inner")
            with self.pw.Application.begin("Modify", shock_inner) as modify_mode:
                transform = Transform.scaling(
                    [self.shock_pull_factor_x, self.shock_pull_factor_y, 1],
                    anchor=self.pt11
                )
                self.pw.Entity.transform(transform, modify_mode.getEntities())
        self.connectors['shock_inner'] = shock_inner
        self.pw.Display.resetView("-Z")

        self.pw.Application.setClipboard(self.connectors['shock'])
        with self.pw.Application.begin("Paste") as paste_mode:
            shock_outer = paste_mode.getEntities()[0]
            shock_outer.setName("shock_outer")
            with self.pw.Application.begin("Modify", shock_outer) as modify_mode:
                transform = Transform.scaling(
                    [self.shock_push_factor_x, self.shock_push_factor_y, 1],
                    anchor=self.pt11
                )
                self.pw.Entity.transform(transform, modify_mode.getEntities())
        self.connectors['shock_outer'] = shock_outer
        self.pw.Display.resetView("-Z")

    def _build_sym_and_outflow_connectors(self):
        print("\n building symmetry and outflow connectors \n")

        with self.pw.Application.begin("Create") as creator:
            # Symmetry boundary condition connectors
            sym1 = self.pw.SegmentSpline()
            sym1.addPoint(self.pt1)
            sym1.addPoint(self.pt2)
            sym_con_1 = self.pw.Connector()
            sym_con_1.addSegment(sym1)
            sym_con_1.calculateDimension()
            self.connectors['sym1'] = sym_con_1
            sym_con_1.setName("sym1")

            sym2 = self.pw.SegmentSpline()
            sym2.addPoint(self.pt2)
            sym2.addPoint(self.pt3)
            sym_con_2 = self.pw.Connector()
            sym_con_2.addSegment(sym2)
            sym_con_2.calculateDimension()
            self.connectors['sym2'] = sym_con_2
            sym_con_2.setName("sym2")

            sym3 = self.pw.SegmentSpline()
            sym3.addPoint(self.pt3)
            sym3.addPoint(self.pt4)
            sym_con_3 = self.pw.Connector()
            sym_con_3.addSegment(sym3)
            sym_con_3.calculateDimension()
            self.connectors['sym3'] = sym_con_3
            sym_con_3.setName("sym3")

            sym4 = self.pw.SegmentSpline()
            sym4.addPoint(self.pt4)
            sym4.addPoint(self.pt5)
            sym_con_4 = self.pw.Connector()
            sym_con_4.addSegment(sym4)
            sym_con_4.calculateDimension()
            self.connectors['sym4'] = sym_con_4
            sym_con_4.setName("sym4")

            # Outflow boundary condition connectors
            out1 = self.pw.SegmentSpline()
            out1.addPoint(self.pt10)
            out1.addPoint(self.pt9)
            out_con_1 = self.pw.Connector()
            out_con_1.addSegment(out1)
            out_con_1.calculateDimension()
            self.connectors['out1'] = out_con_1
            out_con_1.setName("out1")

            out2 = self.pw.SegmentSpline()
            out2.addPoint(self.pt9)
            out2.addPoint(self.pt8)
            out_con_2 = self.pw.Connector()
            out_con_2.addSegment(out2)
            out_con_2.calculateDimension()
            self.connectors['out2'] = out_con_2
            out_con_2.setName("out2")

            out3 = self.pw.SegmentSpline()
            out3.addPoint(self.pt8)
            out3.addPoint(self.pt7)
            out_con_3 = self.pw.Connector()
            out_con_3.addSegment(out3)
            out_con_3.calculateDimension()
            self.connectors['out3'] = out_con_3
            out_con_3.setName("out3")

            out4 = self.pw.SegmentSpline()
            out4.addPoint(self.pt7)
            out4.addPoint(self.pt6)
            out_con_4 = self.pw.Connector()
            out_con_4.addSegment(out4)
            out_con_4.calculateDimension()
            self.connectors['out4'] = out_con_4
            out_con_4.setName("out4")

        self.pw.Display.resetView("-Z")

    def _set_dimension_and_spacing(self):
        print("\n setting connector dimensions and spacings \n")

        # =========================== Dimensions ===============================
        DIM_L = self.seed.grid_sizing.lengthwise_dim
        DIM_BL = self.seed.grid_sizing.boundary_layer_dim
        DIM_SHOCK_IN = self.seed.grid_sizing.shock_inner_dim
        DIM_SHOCK_OUT = self.seed.grid_sizing.shock_outer_dim
        DIM_FILLER = self.seed.grid_sizing.filler_dim

        lengthwise_connectors = [self.connectors['bluntnose'],self.connectors['boundary_layer'],self.connectors['shock_inner'],self.connectors['shock'],self.connectors['shock_outer']]
        bl_connectors = [self.connectors['sym1'],self.connectors['out1']]
        filler_connectors = [self.connectors['sym2'],self.connectors['out2']]
        shock_inner_connectors = [self.connectors['sym3'],self.connectors['out3']]
        shock_outer_connectors = [self.connectors['sym4'],self.connectors['out4']]
        all_dimensioned_connectors = lengthwise_connectors + bl_connectors + filler_connectors + shock_inner_connectors + shock_outer_connectors

        # Lengthwise dimensions
        with self.pw.Application.begin("Modify", lengthwise_connectors) as m:
            for connector in lengthwise_connectors:
                connector.setDimension(DIM_L)

        # Spanwise dimensions
        with self.pw.Application.begin("Modify", bl_connectors) as m:
            for connector in bl_connectors:
                connector.setDimension(DIM_BL)

        with self.pw.Application.begin("Modify", filler_connectors) as m:
            for connector in filler_connectors:
                connector.setDimension(DIM_FILLER)

        with self.pw.Application.begin("Modify", shock_inner_connectors) as m:
            for connector in shock_inner_connectors:
                connector.setDimension(DIM_SHOCK_IN)

        with self.pw.Application.begin("Modify", shock_outer_connectors) as m:
            for connector in shock_outer_connectors:
                connector.setDimension(DIM_SHOCK_OUT)

        # =========================== Spacings ===============================
        with self.pw.Application.begin("Modify", all_dimensioned_connectors) as m:        
            for connector in all_dimensioned_connectors:
                connector.replaceDistribution(1,self.pw.DistributionTanh.create())

        # with self.pw.Application.begin("Modify", bl_connectors) as m:        
        #     for connector in bl_connectors:
        #         connector.replaceDistribution(1,self.pw.DistributionGrowth.create())

        # with self.pw.Application.begin("Modify", shock_inner_connectors) as m:        
        #     for connector in shock_inner_connectors:
        #         connector.replaceDistribution(1,self.pw.DistributionGrowth.create())

        # nose spacing
        with self.pw.Application.begin("Modify", lengthwise_connectors) as m:
            dist = self.connectors['bluntnose'].getDistribution(1)
            dist.setBeginSpacing(self.nose_spacing_wall)
            dist = self.connectors['boundary_layer'].getDistribution(1)
            dist.setBeginSpacing(self.nose_spacing_BL)
            dist = self.connectors['shock_inner'].getDistribution(1)
            dist.setBeginSpacing(self.nose_spacing_shock_in)
            dist = self.connectors['shock'].getDistribution(1)
            dist.setBeginSpacing(self.nose_spacing_shock)
            dist = self.connectors['shock_outer'].getDistribution(1)
            dist.setBeginSpacing(self.nose_spacing_shock_out)

        # shock spacing
        with self.pw.Application.begin("Modify", shock_inner_connectors + shock_outer_connectors) as m:
            dist = self.connectors['sym3'].getDistribution(1)
            dist.setEndSpacing(self.shock_spacing_start)
            dist = self.connectors['sym4'].getDistribution(1)
            dist.setBeginSpacing(self.shock_spacing_start)
            dist = self.connectors['out3'].getDistribution(1)
            dist.setEndSpacing(self.shock_spacing_end)
            dist = self.connectors['out4'].getDistribution(1)
            dist.setBeginSpacing(self.shock_spacing_end)

        # BL spacing
        with self.pw.Application.begin("Modify", bl_connectors) as m:
            dist = self.connectors['sym1'].getDistribution(1)
            dist.setBeginSpacing(self.first_cell_height_m)
            print("first grid height")
            print(self.first_cell_height_m)
            dist = self.connectors['out1'].getDistribution(1)
            dist.setBeginSpacing(self.first_grid_height_end)

        # filler spacing
        with self.pw.Application.begin("Modify", bl_connectors) as m:
            dist = self.connectors['sym2'].getDistribution(1)
            dist.setBeginSpacing(self.first_filler_height_nose)
            dist.setEndSpacing(self.last_filler_height_nose)
            dist = self.connectors['out2'].getDistribution(1)
            dist.setBeginSpacing(self.first_filler_height_tail)
            dist.setEndSpacing(self.last_filler_height_tail)
            dist = self.connectors['sym1'].getDistribution(1)
            dist.setEndSpacing(self.first_filler_height_nose)
            print(self.first_filler_height_nose)
            dist = self.connectors['out1'].getDistribution(1)
            dist.setEndSpacing(self.first_filler_height_tail)

    def _build_domains(self):
        self.pw.Application.setGridPreference("Structured")

        with self.pw.Application.begin("Create") as creator:
            # BL domain
            print("\n building boundary layer domain \n")
            edge1 = self.pw.Edge()
            edge1.addConnector(self.connectors['bluntnose'])
            edge2 = self.pw.Edge()
            edge2.addConnector(self.connectors['sym1'])
            edge3 = self.pw.Edge()
            edge3.addConnector(self.connectors['boundary_layer'])
            edge4 = self.pw.Edge()
            edge4.addConnector(self.connectors['out1'])
            domain1 = self.pw.DomainStructured()
            domain1.addEdge(edge1)
            domain1.addEdge(edge2)
            domain1.addEdge(edge3)
            domain1.addEdge(edge4)
            self.domains['boundary_layer'] = domain1
            self.pw.Display.resetView("-Z")

            # Filler domain
            print("\n building intermediate domain \n")
            edge1 = self.pw.Edge()
            edge1.addConnector(self.connectors['boundary_layer'])
            edge2 = self.pw.Edge()
            edge2.addConnector(self.connectors['sym2'])
            edge3 = self.pw.Edge()
            edge3.addConnector(self.connectors['shock_inner'])
            edge4 = self.pw.Edge()
            edge4.addConnector(self.connectors['out2'])
            domain2 = self.pw.DomainStructured()
            domain2.addEdge(edge1)
            domain2.addEdge(edge2)
            domain2.addEdge(edge3)
            domain2.addEdge(edge4)
            self.domains['filler'] = domain2
            self.pw.Display.resetView("-Z")

            # Inner shock domain
            print("\n building inner shock domain \n")
            edge1 = self.pw.Edge()
            edge1.addConnector(self.connectors['shock_inner'])
            edge2 = self.pw.Edge()
            edge2.addConnector(self.connectors['sym3'])
            edge3 = self.pw.Edge()
            edge3.addConnector(self.connectors['shock'])
            edge4 = self.pw.Edge()
            edge4.addConnector(self.connectors['out3'])
            domain3 = self.pw.DomainStructured()
            domain3.addEdge(edge1)
            domain3.addEdge(edge2)
            domain3.addEdge(edge3)
            domain3.addEdge(edge4)
            self.domains['shock_inner'] = domain3
            self.pw.Display.resetView("-Z")

            # Outer shock domain
            print("\n building outer shock domain \n")
            edge1 = self.pw.Edge()
            edge1.addConnector(self.connectors['shock'])
            edge2 = self.pw.Edge()
            edge2.addConnector(self.connectors['sym4'])
            edge3 = self.pw.Edge()
            edge3.addConnector(self.connectors['shock_outer'])
            edge4 = self.pw.Edge()
            edge4.addConnector(self.connectors['out4'])
            domain4 = self.pw.DomainStructured()
            domain4.addEdge(edge1)
            domain4.addEdge(edge2)
            domain4.addEdge(edge3)
            domain4.addEdge(edge4)
            self.domains['shock_outer'] = domain4
            self.pw.Display.resetView("-Z")

        # join filler and shock_inner domains
        print("\n joining intermediate domain and inner shock domain \n")
        self.pw.DomainStructured.join((self.domains['filler'],self.domains['shock_inner']))
        self.pw.Connector.join((self.connectors['sym2'], self.connectors['sym3']))
        self.pw.Connector.join((self.connectors['out2'], self.connectors['out3']))
        

        connectors_to_reset_spacing = [self.connectors['sym2'],self.connectors['out2']]
        with self.pw.Application.begin("Modify", connectors_to_reset_spacing) as m:
            for connector in connectors_to_reset_spacing:
                connector.removeAllBreakPoints()
                connector.replaceDistribution(1,self.pw.DistributionTanh.create())

            dist = self.connectors['sym2'].getDistribution(1)
            dist.setEndSpacing(self.shock_spacing_start)
            dist = self.connectors['out2'].getDistribution(1)
            dist.setEndSpacing(self.shock_spacing_end)

        # redo spacing in joined domains
        print("\n redoing spacing on joined domains \n")
        with self.pw.Application.begin("Modify", connectors_to_reset_spacing) as m:
            dist = self.connectors['sym2'].getDistribution(1)
            dist.setBeginSpacing(self.first_filler_height_nose)
            dist.setEndSpacing(self.shock_spacing_start)
            dist = self.connectors['out2'].getDistribution(1)
            dist.setBeginSpacing(self.first_filler_height_tail)
            dist.setEndSpacing(self.shock_spacing_end)
            dist = self.connectors['sym1'].getDistribution(1)
            dist.setEndSpacing(self.first_filler_height_nose)
            dist = self.connectors['out1'].getDistribution(1)
            dist.setEndSpacing(self.first_filler_height_tail)
            dist = self.connectors['boundary_layer'].getDistribution(1)
            dist.setBeginSpacing(self.nose_spacing_BL)
            dist = self.connectors['shock'].getDistribution(1)
            dist.setBeginSpacing(self.nose_spacing_shock)
   
    def _smooth_firstpass(self):
        smoothing_iterations = self.seed.grid_sizing.lengthwise_dim

        bl_domain = self.domains['boundary_layer']
        filler_domain = self.domains['filler']
        # shock_inner_domain = self.domains['shock_inner']

        with self.pw.Application.begin("EllipticSolver", bl_domain) as solver:
            print("\n smoothing boundary layer domain \n")
            bl_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=1)
            bl_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
            bl_domain.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=1)
            
            bl_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
            bl_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
            bl_domain.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=2)

            bl_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=3)
            bl_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=3)
            bl_domain.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)

            bl_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)
            bl_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
            bl_domain.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=4)

            solver.run(smoothing_iterations)
            bl_domain.setEllipticSolverAttribute("MultiGridRelaxationFactor", 1e-7)
            self.pw.Display.resetView("-Z")

        with self.pw.Application.begin("Modify", self.connectors['boundary_layer']) as m:
            dist = self.connectors['boundary_layer'].getDistribution(1)
            dist.setBeginSpacing(self.nose_spacing_BL)

        with self.pw.Application.begin("EllipticSolver", filler_domain) as solver:
            print("\n smoothing intermediate domain \n")
            filler_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Adjacent", edge=1)
            filler_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
            filler_domain.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=1)
            
            filler_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
            filler_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
            filler_domain.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=2)

            filler_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=3)
            filler_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=3)
            filler_domain.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)

            filler_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)
            filler_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
            filler_domain.setEllipticSolverAttribute("EdgeConstraint", "Floating", edge=4)

        with self.pw.Application.begin("EllipticSolver", bl_domain) as solver:
            bl_domain.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=3)

        with self.pw.Application.begin("EllipticSolver", [bl_domain,filler_domain]) as solver:
            solver.run("Initialize")
            solver.run(4*smoothing_iterations)
            self.pw.Display.resetView("-Z")
            filler_domain.setEllipticSolverAttribute("MultiGridRelaxationFactor", 1e-7)


        shock_outer_domain = self.domains['shock_outer']
        with self.pw.Application.begin("EllipticSolver", shock_outer_domain) as solver:
            print("\n smoothing outer domain \n")
            shock_outer_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Adjacent", edge=1)
            shock_outer_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
            shock_outer_domain.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=1)
            
            shock_outer_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
            shock_outer_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
            shock_outer_domain.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=2)

            shock_outer_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=3)
            shock_outer_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=3)
            shock_outer_domain.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)

            shock_outer_domain.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)
            shock_outer_domain.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
            shock_outer_domain.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=4)
            solver.run("Initialize")

        with self.pw.Application.begin("EllipticSolver", [filler_domain,shock_outer_domain]) as solver:
            solver.run(smoothing_iterations)
            self.pw.Display.resetView("-Z")

    def _extrude_to_3d(self):
        """Extrude to 3D with rotation"""
        self._print_step(13, "Extrude to 3D")
        
        extrusion_angle = self.seed.grid_sizing.extrusion_angle_deg
        
        # Get all domains as tuple
        all_domains = tuple(self.domains.values())
        
        if not all_domains:
            raise ValueError("No domains found in self.domains")
        
        # Translate
        with self.pw.Application.begin("Modify", all_domains) as m:
            transform = Transform.translation([0, 0.001, 0])
            self.pw.Entity.transform(transform, m.getEntities())
        
        # Create unstructured faces and extrude block
        with self.pw.Application.begin("Create") as creator:
            face_unstructured = self.pw.FaceUnstructured.createFromDomains(all_domains)
            face1 = face_unstructured[0]
            block1 = self.pw.BlockExtruded()
            block1.addFace(face1)
            self.block = block1
        
        # Run extrusion solver
        with self.pw.Application.begin("ExtrusionSolver", self.block) as extrusion:
            self.block.setExtrusionSolverAttribute("Mode", "Rotate")
            self.block.setExtrusionSolverAttribute("RotateAxisStart", (1, 0, 0))
            self.block.setExtrusionSolverAttribute("RotateAxisEnd", (-1, 0, 0))
            self.block.setExtrusionSolverAttribute("RotateAngle", extrusion_angle)
            extrusion.run(1)
    
    def _assign_boundary_conditions(self):
        """Assign boundary conditions"""
        self._print_step(14, "Assign boundary conditions")
        
        # Wall BC
        wall_bc = self.pw.BoundaryCondition.create()
        wall_bc.setName("wall")
        wall_bc.setPhysicalType("Wall")
        wall_bc.apply((self.block, self.pw.GridEntity.getByName("dom-5")))
        
        # Symmetry BC
        sym_bc = self.pw.BoundaryCondition.create()
        sym_bc.setName("sym")
        sym_bc.setPhysicalType("Symmetry")
        for dom_name in ["dom-1", "dom-2", "dom-4", "dom-13", "dom-14", "dom-15", "dom-8", "dom-7", "dom-6"]:
            try:
                sym_bc.apply((self.block, self.pw.GridEntity.getByName(dom_name)))
            except:
                pass
        
        # Inlet BC
        inflow_bc = self.pw.BoundaryCondition.create()
        inflow_bc.setName("inflow")
        inflow_bc.setPhysicalType("Velocity Inlet")
        inflow_bc.apply((self.block, self.pw.GridEntity.getByName("dom-9")))
        
        # Outflow BC
        outflow_bc = self.pw.BoundaryCondition.create()
        outflow_bc.setName("outflow")
        outflow_bc.setPhysicalType("Outflow")
        for dom_name in ["dom-10", "dom-11", "dom-12"]:
            try:
                outflow_bc.apply((self.block, self.pw.GridEntity.getByName(dom_name)))
            except:
                pass
        
        # Volume condition
        fluid_vc = self.pw.VolumeCondition.create()
        fluid_vc.setName("fluid")
        fluid_vc.setPhysicalType("Fluid")
        fluid_vc.apply(self.block)
    
    def _export_grid(self) -> Tuple[Path, Path]:
        """Export to CAS and PW files using absolute paths"""
        self._print_step(15, "Export grid")
        
        # Write to case directory (not grid subdirectory)
        cas_path = (self.case_dir / "grid.cas").resolve()
        pw_path = (self.case_dir / "grid.pw").resolve()
        
        with self.pw.Application.begin("CaeExport") as export_mode:
            export_mode.addAllEntities()
            export_mode.initialize(str(cas_path), strict=True, type="CAE")
            export_mode.verify()
            export_mode.write()
        
        
        self.pw.Application.save(str(pw_path))
        
        return cas_path, pw_path

    def _save_grid_2D(self):
        path_2D = (self.case_dir / "2D_grid.pw").resolve()
        self.pw.Application.save(str(path_2D))
        print("saved 2D_grid.pw")

    def _cleanup(self):
        """Close Pointwise"""
        if self.glf is not None:
            try:
                self.glf.close()
            except:
                pass
    
    def _print_header(self, title: str):
        """Print header"""
        print(f"\n{'='*70}")
        print(f"  {title}")
        print(f"{'='*70}\n")
    
    def _print_step(self, step_num: int, title: str):
        """Print step"""
        if self.verbose:
            print(f"\n[{step_num}] {title}")
    
    def _extract_grid_quality_metrics(self) -> Dict:
        """Extract grid quality metrics from all 2D domains using Pointwise Examine"""
        self._print_step(12, "Extract grid quality metrics")
        
        metrics = {
            'quad_cell_count': None,
            'skew_equiangle_max': None,
            'area_ratio_max': None,
            'aspect_ratio_max': None,
            'first_cell_height_m': self.first_cell_height_m,
        }
        
        try:
            # Get all domains as tuple
            all_domains = tuple(self.domains.values())
            
            if not all_domains:
                raise ValueError("No domains found in self.domains")
            
            # Total quad cells from all domains
            quad_count = sum(domain.getQuadrangleCellCount() for domain in all_domains)
            metrics['quad_cell_count'] = quad_count
            
            # Domain Skew (Equiangle deviation)
            with self.pw.Examine("DomainSkewEquiangle") as exam:
                exam.addEntity(all_domains)
                exam.examine()
                metrics['skew_equiangle_max'] = exam.getMaximum()
            
            # Domain Area Ratio
            with self.pw.Examine("DomainAreaRatio") as exam:
                exam.addEntity(all_domains)
                exam.examine()
                metrics['area_ratio_max'] = exam.getMaximum()
            
            # Domain Aspect Ratio
            with self.pw.Examine("DomainAspectRatio") as exam:
                exam.addEntity(all_domains)
                exam.examine()
                metrics['aspect_ratio_max'] = exam.getMaximum()
            
            if self.verbose:
                print(f"  Grid quality metrics ({len(all_domains)} domains):")
                print(f"    Quad cells:        {metrics['quad_cell_count']:,}")
                print(f"    Skew (equiangle):  {metrics['skew_equiangle_max']:.6f}")
                print(f"    Area ratio:        {metrics['area_ratio_max']:.6f}")
                print(f"    Aspect ratio:      {metrics['aspect_ratio_max']:.6f}")
                print(f"    First cell height: {metrics['first_cell_height_m']:.6e} m")
            
            return metrics
        
        except Exception as e:
            if self.verbose:
                print(f"  ⚠ Could not extract all metrics: {e}")
                import traceback
                traceback.print_exc()
            return metrics