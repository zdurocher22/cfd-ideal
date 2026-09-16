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
            self._build_outer_connector()
            self._build_sym_and_outflow_connectors()
            self._set_dimension_and_spacing()
            self._build_domains()
            self._smooth()
            self._save_grid_2D()
            print("saved 2D")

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
        """Load shock curve"""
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
        self.first_cell_height_m = grid_seed.user_first_cell_height_m
        self.shock_spacing_start = grid_seed.shock_spacing_start
        self.nose_spacing_wall = grid_seed.nose_spacing_wall
        RAMC_BASE = (RAMC_R * math.cos(RAMC_ANGLE) + math.tan(RAMC_ANGLE) * (RAMC_L - RAMC_R * (1 - math.sin(RAMC_ANGLE))))

        self.x_shock = abs(self.shock_points[0][0])     # x distance from nose to shock
        self.y_shock = self.shock_points[-1][1]         # y value of shock at tail

        # === Scaling factors used in creating connector geometry ===
        shock_offset_outward_y = shock_x_y_scale*shock_offset_outward_x

        self.shock_push_factor_x = 1 + shock_offset_outward_x / (RAMC_L + self.x_shock)
        self.shock_push_factor_y = 1 + shock_offset_outward_y / self.y_shock


        # === Spacing constraints for node distributions ===
        self.first_grid_height_end = self.first_cell_height_m*self.blt_end/self.blt_start
        self.shock_spacing_end = shock_x_y_scale*self.shock_spacing_start

        self.nose_spacing_BL = self.nose_spacing_wall * (1 + self.blt_start/RAMC_R)
        shock_adjustment = 1

        self.nose_spacing_shock = shock_adjustment * self.nose_spacing_wall * (1 + self.x_shock/RAMC_R)

        # === Ensure 1st point in shock curve has y = 0 ===
        self.selected_shock_points = self.shock_points.copy()
        self.selected_shock_points[0] = (self.selected_shock_points[0][0], 0.0, self.selected_shock_points[0][2])

        # Ensure 2nd point in shock curve has same x value as 1st point (vertical line)
        self.selected_shock_points[1] = (self.selected_shock_points[0][0] ,self.selected_shock_points[1][1], self.selected_shock_points[1][2])

        # === Important points for connector geometry ===   
        # The origin 0,0,0 is at the nose of the RAMC vehicle      
        self.pt1  = (0,0,0)
        self.pt2 = (0-self.x_shock,0,0)
        self.pt3 = (0-self.x_shock - shock_offset_outward_x,0,0)
        self.pt4 = (RAMC_L,self.y_shock + shock_offset_outward_y,0)
        self.pt5 = (RAMC_L,self.y_shock,0)
        self.pt6 = (RAMC_L,RAMC_BASE,0)
        self.pt7 = (RAMC_R,0,0)
        self.pt8 = (RAMC_R*(1-math.sin(RAMC_ANGLE)),RAMC_R*math.cos(RAMC_ANGLE),0)
        self.anchor = (RAMC_L,0,0)

    def _build_RAMC_connectors(self):
        print("\n building RAMC shape \n")

        self.pw.Connector.setDefault("Dimension", 50)

        with self.pw.Application.begin("Create") as creator:
            
            # Blunt nose
            bluntnose_seg = self.pw.SegmentCircle()
            bluntnose_seg.addPoint(self.pt1)
            bluntnose_seg.addPoint(self.pt7)
            bluntnose_seg.setEndAngle(90 - self.seed.geometry.cone_angle_deg)
            bluntnose_seg.flipArc()
            bluntnose_con = self.pw.Connector()
            bluntnose_con.addSegment(bluntnose_seg)
            bluntnose_con.calculateDimension()
            self.connectors['bluntnose'] = bluntnose_con

            # Cone
            cone_seg = self.pw.SegmentSpline()
            cone_seg.addPoint(self.pt8)
            cone_seg.addPoint(self.pt6)
            cone_con = self.pw.Connector()
            cone_con.addSegment(cone_seg)
            cone_con.calculateDimension()
            self.connectors['cone'] = cone_con
            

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

    def _build_outer_connector(self):
        print("\n building shock refinement zone \n")

        self.pw.Connector.setDefault("Dimension", 50)

        self.pw.Application.setClipboard(self.connectors['shock'])
        with self.pw.Application.begin("Paste") as paste_mode:
            shock_outer = paste_mode.getEntities()[0]
            shock_outer.setName("shock_outer")
            with self.pw.Application.begin("Modify", shock_outer) as modify_mode:
                transform = Transform.scaling(
                    [self.shock_push_factor_x, self.shock_push_factor_y, 1],
                    anchor=self.anchor
                )
                self.pw.Entity.transform(transform, modify_mode.getEntities())
        self.connectors['shock_outer'] = shock_outer
        self.pw.Display.resetView("-Z")

    def _build_sym_and_outflow_connectors(self):
        print("\n building symmetry and outflow connectors \n")

        with self.pw.Application.begin("Create") as creator:
            # Symmetry boundary condition connectors
            sym_inner = self.pw.SegmentSpline()
            sym_inner.addPoint(self.pt1)
            sym_inner.addPoint(self.pt2)
            sym_con_inner = self.pw.Connector()
            sym_con_inner.addSegment(sym_inner)
            sym_con_inner.calculateDimension()
            self.connectors['sym_inner'] = sym_con_inner
            sym_con_inner.setName("sym_inner")

            sym_outer = self.pw.SegmentSpline()
            sym_outer.addPoint(self.pt2)
            sym_outer.addPoint(self.pt3)
            sym_con_outer = self.pw.Connector()
            sym_con_outer.addSegment(sym_outer)
            sym_con_outer.calculateDimension()
            self.connectors['sym_outer'] = sym_con_outer
            sym_con_outer.setName("sym_outer")


            # Outflow boundary condition connectors
            out_inner = self.pw.SegmentSpline()
            out_inner.addPoint(self.pt6)
            out_inner.addPoint(self.pt5)
            out_con_inner = self.pw.Connector()
            out_con_inner.addSegment(out_inner)
            out_con_inner.calculateDimension()
            self.connectors['out_inner'] = out_con_inner
            out_con_inner.setName("out_inner")

            out_outer = self.pw.SegmentSpline()
            out_outer.addPoint(self.pt5)
            out_outer.addPoint(self.pt4)
            out_con_outer = self.pw.Connector()
            out_con_outer.addSegment(out_outer)
            out_con_outer.calculateDimension()
            self.connectors['out_outer'] = out_con_outer
            out_con_outer.setName("out_outer")


        self.pw.Display.resetView("-Z")

    def _set_dimension_and_spacing(self):
        print("\n setting connector dimensions and spacings \n")

        # =========================== Dimensions ===============================
        DIM_L = self.seed.grid_sizing.lengthwise_dim
        DIM_INNER = self.seed.grid_sizing.inner_dim
        DIM_OUTER = self.seed.grid_sizing.outer_dim

        lengthwise_connectors = [self.connectors['bluntnose'],self.connectors['shock'],self.connectors['shock_outer']]
        inner_connectors = [self.connectors['sym_inner'],self.connectors['out_inner']]
        outer_connectors = [self.connectors['sym_outer'],self.connectors['out_outer']]
        all_dimensioned_connectors = lengthwise_connectors + inner_connectors + outer_connectors

        # Lengthwise dimensions
        with self.pw.Application.begin("Modify", lengthwise_connectors) as m:
            for connector in lengthwise_connectors:
                connector.setDimension(DIM_L)

        # Spanwise dimensions
        with self.pw.Application.begin("Modify", inner_connectors) as m:
            for connector in inner_connectors:
                connector.setDimension(DIM_INNER)

        with self.pw.Application.begin("Modify", outer_connectors) as m:
            for connector in outer_connectors:
                connector.setDimension(DIM_OUTER)


        # =========================== Spacings ===============================
        with self.pw.Application.begin("Modify", all_dimensioned_connectors) as m:        
            for connector in all_dimensioned_connectors:
                connector.replaceDistribution(1,self.pw.DistributionTanh.create())

        # nose spacing
        with self.pw.Application.begin("Modify", lengthwise_connectors) as m:
            for connector in lengthwise_connectors:
                dist = connector.getDistribution(1)
                dist.setBeginSpacing(self.nose_spacing_wall)

        # shock spacing
        with self.pw.Application.begin("Modify", [self.connectors['sym_inner'],self.connectors['sym_outer'],self.connectors['out_inner'],self.connectors['out_outer']]) as m:
            dist = self.connectors['sym_inner'].getDistribution(1)
            dist.setEndSpacing(self.shock_spacing_start)
            dist = self.connectors['sym_outer'].getDistribution(1)
            dist.setBeginSpacing(self.shock_spacing_start)
            dist = self.connectors['out_inner'].getDistribution(1)
            dist.setEndSpacing(self.shock_spacing_end)
            dist = self.connectors['out_outer'].getDistribution(1)
            dist.setBeginSpacing(self.shock_spacing_end)

        # BL spacing
        with self.pw.Application.begin("Modify", inner_connectors) as m:
            dist = self.connectors['sym_inner'].getDistribution(1)
            dist.setBeginSpacing(self.first_cell_height_m)
            dist = self.connectors['out_inner'].getDistribution(1)
            dist.setBeginSpacing(self.first_grid_height_end)

    def _build_domains(self):
        self.pw.Application.setGridPreference("Structured")

        with self.pw.Application.begin("Create") as creator:
            # inner domain
            print("\n building inner domain \n")
            edge1 = self.pw.Edge()
            edge1.addConnector(self.connectors['bluntnose'])
            edge2 = self.pw.Edge()
            edge2.addConnector(self.connectors['sym_inner'])
            edge3 = self.pw.Edge()
            edge3.addConnector(self.connectors['shock'])
            edge4 = self.pw.Edge()
            edge4.addConnector(self.connectors['out_inner'])
            domain1 = self.pw.DomainStructured()
            domain1.addEdge(edge1)
            domain1.addEdge(edge2)
            domain1.addEdge(edge3)
            domain1.addEdge(edge4)
            self.domains['inner'] = domain1
            self.pw.Display.resetView("-Z")

            # outer domain
            print("\n building outer domain \n")
            edge1 = self.pw.Edge()
            edge1.addConnector(self.connectors['shock'])
            edge2 = self.pw.Edge()
            edge2.addConnector(self.connectors['sym_outer'])
            edge3 = self.pw.Edge()
            edge3.addConnector(self.connectors['shock_outer'])
            edge4 = self.pw.Edge()
            edge4.addConnector(self.connectors['out_outer'])
            domain4 = self.pw.DomainStructured()
            domain4.addEdge(edge1)
            domain4.addEdge(edge2)
            domain4.addEdge(edge3)
            domain4.addEdge(edge4)
            self.domains['outer'] = domain4
            self.pw.Display.resetView("-Z")
   
    def _smooth(self):
        smoothing_iterations = 1000
        print("smoothing_iterations")
        print(smoothing_iterations)

        inner = self.domains['inner']
        outer = self.domains['outer']

        with self.pw.Application.begin("EllipticSolver", inner) as solver:
            print("\n smoothing boundary layer domain \n")
            inner.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=1)
            inner.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
            inner.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=1)
            
            inner.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
            inner.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
            inner.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=2)

            inner.setEllipticSolverAttribute("EdgeSpacingCalculation", self.seed.grid_sizing.shock_spacing_start, edge=3)
            inner.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=3)
            inner.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)

            inner.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)
            inner.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
            inner.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=4)

            solver.run(10*smoothing_iterations)
            self.pw.Display.resetView("-Z")

        # this next bit gets the shock spacing to behave correctly
        with self.pw.Application.begin("EllipticSolver", inner) as solver:
            print("\n smoothing boundary layer domain \n")
            inner.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=1)
            inner.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
            inner.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=1)
            
            inner.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
            inner.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
            inner.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=2)

            inner.setEllipticSolverAttribute("EdgeSpacingCalculation", self.seed.grid_sizing.shock_spacing_start, edge=3)
            inner.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=3)
            inner.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=3)

            inner.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)
            inner.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
            inner.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=4)

            solver.run(smoothing_iterations)
            self.pw.Display.resetView("-Z")

        with self.pw.Application.begin("EllipticSolver", outer) as solver:
            print("\n smoothing intermediate domain \n")
            outer.setEllipticSolverAttribute("EdgeSpacingCalculation", self.seed.grid_sizing.shock_spacing_start, edge=1)
            outer.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
            outer.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=1)
            
            outer.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
            outer.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
            outer.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=2)

            outer.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=3)
            outer.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=3)
            outer.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)

            outer.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)
            outer.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
            outer.setEllipticSolverAttribute("EdgeConstraint", "Floating", edge=4)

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
        wall_bc.apply((self.block, self.pw.GridEntity.getByName("dom-3")))
        
        # Inlet BC
        inflow_bc = self.pw.BoundaryCondition.create()
        inflow_bc.setName("inflow")
        inflow_bc.setPhysicalType("Velocity Inlet")
        inflow_bc.apply((self.block, self.pw.GridEntity.getByName("dom-6")))
        
        # Outflow BC
        outflow_bc = self.pw.BoundaryCondition.create()
        outflow_bc.setName("outflow")
        outflow_bc.setPhysicalType("Outflow")
        for dom_name in ["dom-7", "dom-8"]:
            try:
                outflow_bc.apply((self.block, self.pw.GridEntity.getByName(dom_name)))
            except:
                pass

        # Symmetry BC
        sym_bc = self.pw.BoundaryCondition.create()
        sym_bc.setName("sym")
        sym_bc.setPhysicalType("Symmetry")
        for dom_name in ["dom-1", "dom-2", "dom-4", "dom-5", "dom-9", "dom-10"]:
            try:
                sym_bc.apply((self.block, self.pw.GridEntity.getByName(dom_name)))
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