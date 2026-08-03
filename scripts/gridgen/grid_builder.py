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
import csv

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pointwise import GlyphClient
from pointwise.glyphapi import *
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
                    'grid_sizing': {
                        'lengthwise_dim': self.seed.grid_sizing.lengthwise_dim,
                        'shock_to_body_points': self.seed.grid_sizing.shock_to_body_points,
                        'shock_to_edge_points': self.seed.grid_sizing.shock_to_edge_points,
                        'extrusion_angle_deg': self.seed.grid_sizing.extrusion_angle_deg,
                        'push_ratio': self.seed.grid_sizing.push_ratio,
                    },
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
            
            if self.verbose:
                print(f"  Saved metrics report: {report_path.name}")
        
        except ImportError:
            if self.verbose:
                print(f"  ⚠ PyYAML not installed, skipping metrics report")
        except Exception as e:
            if self.verbose:
                print(f"  ⚠ Could not save metrics report: {e}")

    def generate(self) -> GridGenerationResult:
        """Execute full grid generation pipeline"""
        try:
            if self.verbose:
                self._print_header("GRID GENERATION")
            
            self._setup_pointwise()
            self._load_inputs()
            self._validate_inputs()
            self._calculate_shock_scaling()
            self._define_geometry_points()
            self._create_ramc_geometry()
            self._create_shock_spline()
            self._create_boundary_connectors()
            self._setup_mesh_spacing()
            self._create_2d_domains()
            self._smooth_domains()
            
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
            
            if self.verbose:
                print(f"\n✓ Grid generation succeeded")
                print(f"  CAS: {cas_path.name}")
                print(f"  PW:  {pw_path.name}")
            
            # ===== NEW: Save metrics to YAML =====
            self._save_metrics_report(cas_path.parent, metrics)
            
            return result
        
        except Exception as e:
            if self.verbose:
                print(f"\n✗ Grid generation failed: {e}")
                import traceback
                traceback.print_exc()
            
            return GridGenerationResult(
                success=False,
                error_message=str(e)
            )
        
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
        
        if self.verbose:
            print("  ✓ Pointwise initialized (batch mode)")
    
    def _load_inputs(self):
        """Load shock curve and first cell height"""
        self._print_step(2, "Load inputs")
        
        # Load shock curve
        shock_csv = self.grid_dir / "shock_curve_2d.csv"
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
        
        if self.verbose:
            print(f"  Loaded shock curve: {len(self.shock_points)} points")
            print(f"    x range: {self.shock_points[0][0]:.6f} to {self.shock_points[-1][0]:.6f}")
            print(f"    y range: {min(pt[1] for pt in self.shock_points):.6f} to {max(pt[1] for pt in self.shock_points):.6f}")
        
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
            if self.verbose:
                print(f"  Shock ends at x = {x_last:.6f} m (before RAMC_L = {RAMC_L})")
                print(f"  Extrapolating to x = {RAMC_L} m")
            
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
                
                if self.verbose:
                    print(f"  Added extrapolated point: ({RAMC_L:.6f}, {y_extrapolated:.6f}, 0)")
        
        # Load first cell height
        dims_json = self.grid_dir / "predicted_dims.json"
        if dims_json.exists():
            with open(dims_json, 'r') as f:
                dims_data = json.load(f)
            self.first_cell_height_m = dims_data.get('first_cell_height_m', 0.0001)
            if self.verbose:
                print(f"  Loaded first cell height: {self.first_cell_height_m:.6e} m")
        else:
            self.first_cell_height_m = 0.0001
            if self.verbose:
                print(f"  ⚠ first_cell_height_m not found, using default: {self.first_cell_height_m:.6e} m")

    def _validate_inputs(self):
        """Validate inputs"""
        self._print_step(3, "Validate inputs")
        
        if len(self.shock_points) < 2:
            raise ValueError(f"Shock curve has {len(self.shock_points)} points (need ≥2)")
        
        if self.seed.grid_sizing.push_ratio <= 0:
            raise ValueError(f"push_ratio must be > 0, got {self.seed.grid_sizing.push_ratio}")
        
        if self.verbose:
            print(f"  ✓ All inputs valid")
    
    def _calculate_shock_scaling(self):
        """Calculate shock scaling from geometry and push_ratio"""
        self._print_step(4, "Calculate shock scaling")
        
        RAMC_L = self.seed.geometry.total_length_m
        RAMC_R = self.seed.geometry.nose_radius_m
        RAMC_angle = math.radians(self.seed.geometry.cone_angle_deg)
        push_ratio = self.seed.grid_sizing.push_ratio
        
        # Use trimmed shock points
        x_shock_0 = self.shock_points[0][0]
        y_shock_L = self.shock_points[-1][1]
        
        y_ramc_tail = (RAMC_R * math.cos(RAMC_angle) + 
                    math.tan(RAMC_angle) * (RAMC_L - RAMC_R * (1 - math.sin(RAMC_angle))))
        
        # Updated scaling formulas
        self.shock_scale_x = (RAMC_L + abs(x_shock_0) * push_ratio) / RAMC_L
    
        self.shock_scale_y = (y_shock_L + (y_shock_L - y_ramc_tail) * push_ratio) / y_shock_L
        
        # Z scaling
        self.shock_scale_z = 1.0
        
        if self.shock_scale_x <= 0:
            raise ValueError(f"Invalid x scaling: {self.shock_scale_x:.6f} (must be > 0)")
        
        if self.shock_scale_y <= 0:
            raise ValueError(f"Invalid y scaling: {self.shock_scale_y:.6f} (must be > 0)")
        
        if self.verbose:
            print(f"  Shock scaling (push_ratio={push_ratio}):")
            print(f"    x_shock[0]: {x_shock_0:.6f} m")
            print(f"    y_shock[-1]: {y_shock_L:.6f} m")
            print(f"    y_ramc_tail: {y_ramc_tail:.6f} m")
            print(f"    scale_x: {self.shock_scale_x:.6f}")
            print(f"    scale_y: {self.shock_scale_y:.6f}")
            print(f"    scale_z: {self.shock_scale_z:.6f}")
    
    def _define_geometry_points(self):
        """Define all geometry points following structured_shock_viscous.py pattern"""
        self._print_step(5, "Define geometry points")
        
        RAMC_L = self.seed.geometry.total_length_m
        RAMC_R = self.seed.geometry.nose_radius_m
        RAMC_angle = math.radians(self.seed.geometry.cone_angle_deg)
        
        # Shock data already trimmed in _load_inputs()
        self.selected_shock_points = self.shock_points.copy()
        
        # Set first point y to zero
        self.selected_shock_points[0] = (self.selected_shock_points[0][0], 0.0, self.selected_shock_points[0][2])
        
        # Define points (matching structured_shock_viscous.py naming)
        self.pt1 = (0, 0, 0)
        self.pt2 = self.selected_shock_points[0]
        self.pt5 = self.selected_shock_points[-1]
        self.pt7 = (RAMC_L, 0, 0)
        self.pt8 = (RAMC_R, 0, 0)
        
        # RAMC tail surface
        self.pt6 = (RAMC_L, 
                    RAMC_R * math.cos(RAMC_angle) + math.tan(RAMC_angle) * (RAMC_L - RAMC_R * (1 - math.sin(RAMC_angle))), 
                    0)
        
        # Scaled shock points (matching formula from structured_shock_viscous.py)
        # pt4 = (pt5[0], pt5[1]*SHOCK_SCALE_Y, pt5[2])
        self.pt4 = (self.pt5[0], self.pt5[1] * self.shock_scale_y, self.pt5[2])
        
        # pt3 = ((pt2[0]-RAMC_L)*SHOCK_SCALE_X + RAMC_L, pt2[1], pt2[2])
        self.pt3 = ((self.pt2[0] - RAMC_L) * self.shock_scale_x + RAMC_L, self.pt2[1], self.pt2[2])
        
        if self.verbose:
            print(f"  Geometry points defined:")
            print(f"    pt1 (origin):        {self.pt1}")
            print(f"    pt2 (shock nose):    {self.pt2}")
            print(f"    pt3 (scaled shock nose): {self.pt3}")
            print(f"    pt5 (shock tail):    {self.pt5}")
            print(f"    pt4 (scaled shock tail): {self.pt4}")
    
    def _create_ramc_geometry(self):
        """Build RAMC geometry (following structured_shock_viscous.py)"""
        self._print_step(6, "Create RAMC geometry")
        
        if self.verbose:
            print(f"  RAMC geometry:")
            print(f"    Length: {self.seed.geometry.total_length_m} m")
            print(f"    Nose radius: {self.seed.geometry.nose_radius_m} m")
            print(f"    Cone angle: {self.seed.geometry.cone_angle_deg}°")
        
        self.pw.Connector.setDefault("Dimension", 50)
        
        with self.pw.Application.begin("Create") as creator:
            # Centerline
            centerline_seg = self.pw.SegmentSpline()
            centerline_seg.addPoint(self.pt1)
            centerline_seg.addPoint(self.pt7)
            centerline_con = self.pw.Connector()
            centerline_con.addSegment(centerline_seg)
            centerline_con.calculateDimension()
            self.connectors['centerline'] = centerline_con
            
            # Blunt nose
            bluntnose_seg = self.pw.SegmentCircle()
            bluntnose_seg.addPoint(self.pt1)
            bluntnose_seg.addPoint(self.pt8)
            bluntnose_seg.setEndAngle(81)
            bluntnose_seg.flipArc()
            bluntnose_con = self.pw.Connector()
            bluntnose_con.addSegment(bluntnose_seg)
            bluntnose_con.calculateDimension()
            self.connectors['bluntnose'] = bluntnose_con
            
            # Get position at end of arc
            pt9 = bluntnose_seg.getPosition(1, arc=True)
            
            # Cone
            cone_seg = self.pw.SegmentSpline()
            cone_seg.addPoint(pt9)
            cone_seg.addPoint(self.pt6)
            cone_con = self.pw.Connector()
            cone_con.addSegment(cone_seg)
            cone_con.calculateDimension()
            self.connectors['cone'] = cone_con
            
            # Base
            base_seg = self.pw.SegmentSpline()
            base_seg.addPoint(self.pt6)
            base_seg.addPoint(self.pt7)
            base_con = self.pw.Connector()
            base_con.addSegment(base_seg)
            base_con.calculateDimension()
            self.connectors['base'] = base_con
        
        # Join arc and cone
        self.pw.Connector.join((self.connectors['bluntnose'], self.connectors['cone']))
        self.pw.Display.resetView("-Z")
        
        if self.verbose:
            print(f"  ✓ RAMC geometry created")
    
    def _create_shock_spline(self):
        """Create shock spline (following structured_shock_viscous.py)"""
        self._print_step(7, "Create shock spline")
        
        if self.verbose:
            print(f"  Using {len(self.selected_shock_points)} shock points")
        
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
        
        # Copy and scale (outside Create mode)
        if self.verbose:
            print(f"  Copying and scaling shock spline")
        
        self.pw.Application.setClipboard(self.connectors['shock'])
        with self.pw.Application.begin("Paste") as paste_mode:
            outer_con = paste_mode.getEntities()[0]
            outer_con.setName("outer_connector")
            with self.pw.Application.begin("Modify", outer_con) as modify_mode:
                transform = Transform.scaling(
                    [self.shock_scale_x, self.shock_scale_y, self.shock_scale_z],
                    anchor=self.pt7
                )
                self.pw.Entity.transform(transform, modify_mode.getEntities())
        self.connectors['outer'] = outer_con
        
        self.pw.Display.resetView("-Z")
        
        if self.verbose:
            print(f"  ✓ Shock spline created and scaled")
    
    def _create_boundary_connectors(self):
        """Create symmetry and outflow boundary connectors"""
        self._print_step(8, "Create boundary connectors")
        
        self.pw.Connector.setDefault("Dimension", 10)
        
        with self.pw.Application.begin("Create") as creator:
            # Symmetry inner
            sym_seg_inner = self.pw.SegmentSpline()
            sym_seg_inner.addPoint(self.pt1)
            sym_seg_inner.addPoint(self.pt2)
            sym_con_inner = self.pw.Connector()
            sym_con_inner.addSegment(sym_seg_inner)
            sym_con_inner.calculateDimension()
            self.connectors['sym_inner'] = sym_con_inner
            
            # Symmetry outer
            sym_seg_outer = self.pw.SegmentSpline()
            sym_seg_outer.addPoint(self.pt2)
            sym_seg_outer.addPoint(self.pt3)
            sym_con_outer = self.pw.Connector()
            sym_con_outer.addSegment(sym_seg_outer)
            sym_con_outer.calculateDimension()
            self.connectors['sym_outer'] = sym_con_outer
            
            # Outflow inner
            out_seg_inner = self.pw.SegmentSpline()
            out_seg_inner.addPoint(self.pt6)
            out_seg_inner.addPoint(self.pt5)
            out_con_inner = self.pw.Connector()
            out_con_inner.addSegment(out_seg_inner)
            out_con_inner.calculateDimension()
            self.connectors['out_inner'] = out_con_inner
            
            # Outflow outer
            out_seg_outer = self.pw.SegmentSpline()
            out_seg_outer.addPoint(self.pt5)
            out_seg_outer.addPoint(self.pt4)
            out_con_outer = self.pw.Connector()
            out_con_outer.addSegment(out_seg_outer)
            out_con_outer.calculateDimension()
            self.connectors['out_outer'] = out_con_outer
        
        self.pw.Display.resetView("-Z")
        
        if self.verbose:
            print(f"  ✓ Boundary connectors created")
    
    def _setup_mesh_spacing(self):
        """Configure mesh spacing"""
        self._print_step(9, "Setup mesh spacing")
        
        lengthwise_dim = self.seed.grid_sizing.lengthwise_dim
        inner_dim = self.seed.grid_sizing.shock_to_body_points
        outer_dim = self.seed.grid_sizing.shock_to_edge_points
        
        RAMC_R = self.seed.geometry.nose_radius_m

        MIN_WALL = self.first_cell_height_m if self.seed.physics.ivisc else 0.0
        MIN_SHOCK = self.seed.grid_sizing.shock_spacing
        MIN_NOSE = self.seed.grid_sizing.body_nose_spacing
        SHOCK_NOSE_SCALE = (abs(self.pt2[0])+RAMC_R)/(abs(self.pt1[0])+RAMC_R)
        OUTER_NOSE_SCALE = (abs(self.pt3[0])+RAMC_R)/(abs(self.pt1[0])+RAMC_R)*1.3
        DOWNSTREAM_GROWTH_BODY = self.seed.grid_sizing.downstream_growth_factor_body
        DOWNSTREAM_GROWTH_SHOCK = self.seed.grid_sizing.downstream_growth_factor_shock
        
        if self.verbose:
            print(f"  Setting dimensions and spacing")
        
        # Set dimensions
        with self.pw.Application.begin("Modify", self.connectors['bluntnose']) as m:
            self.connectors['bluntnose'].setDimension(lengthwise_dim)
        with self.pw.Application.begin("Modify", self.connectors['shock']) as m:
            self.connectors['shock'].setDimension(lengthwise_dim)
        with self.pw.Application.begin("Modify", self.connectors['outer']) as m:
            self.connectors['outer'].setDimension(lengthwise_dim)
        with self.pw.Application.begin("Modify", self.connectors['sym_inner']) as m:
            self.connectors['sym_inner'].setDimension(inner_dim)
        with self.pw.Application.begin("Modify", self.connectors['out_inner']) as m:
            self.connectors['out_inner'].setDimension(inner_dim)
        with self.pw.Application.begin("Modify", self.connectors['sym_outer']) as m:
            self.connectors['sym_outer'].setDimension(outer_dim)
        with self.pw.Application.begin("Modify", self.connectors['out_outer']) as m:
            self.connectors['out_outer'].setDimension(outer_dim)
        
        # Apply Tanh distributions
        for con_name in ['bluntnose', 'shock', 'outer']:
            with self.pw.Application.begin("Modify", self.connectors[con_name]) as m:
                self.connectors[con_name].replaceDistribution(1, self.pw.DistributionTanh())
        

        # Set spacing at nose
        with self.pw.Application.begin("Modify", self.connectors['bluntnose']) as m:
            dist = self.connectors['bluntnose'].getDistribution(1)
            dist.setBeginSpacing(MIN_NOSE)
        
        with self.pw.Application.begin("Modify", self.connectors['shock']) as m:
            dist = self.connectors['shock'].getDistribution(1)
            dist.setBeginSpacing(MIN_NOSE * SHOCK_NOSE_SCALE)
        
        with self.pw.Application.begin("Modify", self.connectors['outer']) as m:
            dist = self.connectors['outer'].getDistribution(1)
            dist.setBeginSpacing(MIN_NOSE * OUTER_NOSE_SCALE)
        

        # Set spacing at shock
        with self.pw.Application.begin("Modify", self.connectors['sym_inner']) as m:
            dist = self.connectors['sym_inner'].getDistribution(1)
            dist.setEndSpacing(MIN_SHOCK)
        
        with self.pw.Application.begin("Modify", self.connectors['sym_outer']) as m:
            dist = self.connectors['sym_outer'].getDistribution(1)
            dist.setBeginSpacing(MIN_SHOCK)
        
        with self.pw.Application.begin("Modify", self.connectors['out_inner']) as m:
            dist = self.connectors['out_inner'].getDistribution(1)
            dist.setEndSpacing(MIN_SHOCK*DOWNSTREAM_GROWTH_SHOCK)
        
        with self.pw.Application.begin("Modify", self.connectors['out_outer']) as m:
            dist = self.connectors['out_outer'].getDistribution(1)
            dist.setBeginSpacing(MIN_SHOCK*DOWNSTREAM_GROWTH_SHOCK)
        

        # Set wall spacing (only if viscous)
        if self.seed.physics.ivisc == 1 and MIN_WALL > 0:
            with self.pw.Application.begin("Modify", self.connectors['out_inner']) as m:
                dist = self.connectors['out_inner'].getDistribution(1)
                dist.setBeginSpacing(MIN_WALL*DOWNSTREAM_GROWTH_BODY)
            
            with self.pw.Application.begin("Modify", self.connectors['sym_inner']) as m:
                dist = self.connectors['sym_inner'].getDistribution(1)
                dist.setBeginSpacing(MIN_WALL)
        else:
            with self.pw.Application.begin("Modify", self.connectors['out_inner']) as m:
                dist = self.connectors['out_inner'].getDistribution(1)
                newspacing = 2*self.connectors['sym_inner'].getAverageSpacing()
                dist.setBeginSpacing(newspacing)

        
        if self.verbose:
            print(f"  ✓ Mesh spacing configured")
    
    def _create_2d_domains(self):
        """Generate 2D structured domains"""
        self._print_step(10, "Create 2D domains")
        
        self.pw.Application.setGridPreference("Structured")
        
        with self.pw.Application.begin("Create") as creator:
            # Inner domain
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
            
            # Outer domain
            edge1 = self.pw.Edge()
            edge1.addConnector(self.connectors['shock'])
            edge2 = self.pw.Edge()
            edge2.addConnector(self.connectors['sym_outer'])
            edge3 = self.pw.Edge()
            edge3.addConnector(self.connectors['outer'])
            edge4 = self.pw.Edge()
            edge4.addConnector(self.connectors['out_outer'])
            domain2 = self.pw.DomainStructured()
            domain2.addEdge(edge1)
            domain2.addEdge(edge2)
            domain2.addEdge(edge3)
            domain2.addEdge(edge4)
            self.domains['outer'] = domain2
        
        self.pw.Display.resetView("-Z")
        
        if self.verbose:
            print(f"  ✓ 2D domains created")
    

    
    def _smooth_domains(self):
        """Smooth domains with elliptic solver"""
        self._print_step(11, "Smooth domains")
        
        # with self.pw.Application.begin("EllipticSolver", 
        #                                self.domains['inner']) as solver:
        #     self.domains['inner'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=1)
        #     self.domains['inner'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Interpolate", edge=4)
        #     self.domains['inner'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=3)

        #     self.domains['inner'].setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
        #     self.domains['inner'].setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)
        #     solver.run(100)

        # with self.pw.Application.begin("EllipticSolver", 
        #                                self.domains['outer']) as solver:
        #     self.domains['outer'].setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
        #     self.domains['outer'].setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)
        #     solver.run(100)

        # self.pw.Display.resetView("-Z")
        
        # if self.verbose:
        #     print(f"  ✓ Domains smoothed (100 iterations)")


        with self.pw.Application.begin("EllipticSolver", (self.domains['inner'])) as solver:
            self.domains['inner'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=1)
            self.domains['inner'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
            self.domains['inner'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Interpolate", edge=3)
            self.domains['inner'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)

            self.domains['inner'].setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
            self.domains['inner'].setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
            self.domains['inner'].setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=3)
            self.domains['inner'].setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
            
            # allows points to slide to get to more optimal spacing
            self.domains['inner'].setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=1)
            self.domains['inner'].setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)

            solver.run(2*self.seed.grid_sizing.lengthwise_dim)

        with self.pw.Application.begin("EllipticSolver", (self.domains['inner'])) as solver:
            self.domains['inner'].setEllipticSolverAttribute("EdgeSpacingBlend", 20, edge=1)
        
        with self.pw.Application.begin("EllipticSolver", (self.domains['inner'])) as solver:
            self.domains['inner'].setEllipticSolverAttribute("EdgeControl", "HilgenstockWhite", edge=1)
            self.domains['inner'].setEllipticSolverAttribute("EdgeControl", "HilgenstockWhite", edge=2)
            self.domains['inner'].setEllipticSolverAttribute("EdgeControl", "HilgenstockWhite", edge=3)
            self.domains['inner'].setEllipticSolverAttribute("EdgeControl", "HilgenstockWhite", edge=4)
        with self.pw.Application.begin("EllipticSolver", (self.domains['outer'])) as solver:
            self.domains['outer'].setEllipticSolverAttribute("EdgeControl", "HilgenstockWhite", edge=1)
            self.domains['outer'].setEllipticSolverAttribute("EdgeControl", "HilgenstockWhite", edge=2)
            self.domains['outer'].setEllipticSolverAttribute("EdgeControl", "HilgenstockWhite", edge=3)
            self.domains['outer'].setEllipticSolverAttribute("EdgeControl", "HilgenstockWhite", edge=4)


        with self.pw.Application.begin("EllipticSolver", (self.domains['inner'])) as solver:
            # fix points in place to allow edge angle blending to work
            self.domains['inner'].setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=3)
            self.domains['inner'].setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=1)
            # apply orthogonal blending
            self.domains['inner'].setEllipticSolverAttribute("EdgeAngleBlend", 20, edge=1)
            self.domains['inner'].setEllipticSolverAttribute("EdgeAngleBlend", 20, edge=3)

            solver.run(500)

        with self.pw.Application.begin("EllipticSolver", (self.domains['outer'])) as solver:
            self.domains['outer'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Interpolate", edge=1)
            self.domains['outer'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
            self.domains['outer'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=3)
            self.domains['outer'].setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)

            self.domains['outer'].setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
            self.domains['outer'].setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
            self.domains['outer'].setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=3)
            self.domains['outer'].setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)

            self.domains['outer'].setEllipticSolverAttribute("EdgeAngleBlend", 20, edge=1)
            self.domains['outer'].setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)
            solver.run(500)  


    def _extrude_to_3d(self):
        """Extrude to 3D with rotation"""
        self._print_step(13, "Extrude to 3D")
        
        extrusion_angle = self.seed.grid_sizing.extrusion_angle_deg
        
        # Translate
        with self.pw.Application.begin("Modify", 
                                       (self.domains['inner'], self.domains['outer'])) as m:
            transform = Transform.translation([0, 0.001, 0])
            self.pw.Entity.transform(transform, m.getEntities())
        
        # Create unstructured faces and extrude block
        with self.pw.Application.begin("Create") as creator:
            face_unstructured = self.pw.FaceUnstructured.createFromDomains(
                (self.domains['inner'], self.domains['outer'])
            )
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
        
        if self.verbose:
            print(f"  ✓ 3D block extruded ({extrusion_angle}° rotation)")
    
    def _assign_boundary_conditions(self):
        """Assign boundary conditions"""
        self._print_step(14, "Assign boundary conditions")
        
        # Wall BC
        wall_bc = self.pw.BoundaryCondition.create()
        wall_bc.setName("wall")
        wall_bc.setPhysicalType("Wall")
        wall_bc.apply((self.block, self.pw.GridEntity.getByName("dom-3")))
        
        # Symmetry BC
        sym_bc = self.pw.BoundaryCondition.create()
        sym_bc.setName("sym")
        sym_bc.setPhysicalType("Symmetry")
        for dom_name in ["dom-1", "dom-2", "dom-4", "dom-5", "dom-9", "dom-10"]:
            try:
                sym_bc.apply((self.block, self.pw.GridEntity.getByName(dom_name)))
            except:
                pass
        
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
        
        # Volume condition
        fluid_vc = self.pw.VolumeCondition.create()
        fluid_vc.setName("fluid")
        fluid_vc.setPhysicalType("Fluid")
        fluid_vc.apply(self.block)
        
        if self.verbose:
            print(f"  ✓ Boundary conditions assigned")
    
    def _export_grid(self) -> Tuple[Path, Path]:
        """Export to CAS and PW files using absolute paths"""
        self._print_step(15, "Export grid")
        
        # Write to case directory (not grid subdirectory)
        cas_path = (self.case_dir / "grid.cas").resolve()
        pw_path = (self.case_dir / "grid.pw").resolve()
        
        if self.verbose:
            print(f"  Exporting CAS: {cas_path}")
        
        with self.pw.Application.begin("CaeExport") as export_mode:
            export_mode.addAllEntities()
            export_mode.initialize(str(cas_path), strict=True, type="CAE")
            export_mode.verify()
            export_mode.write()
        
        if self.verbose:
            print(f"  Saving PW: {pw_path}")
        
        self.pw.Application.save(str(pw_path))
        
        if self.verbose:
            print(f"  ✓ Grid exported")
            print(f"    CAS: {cas_path}")
            print(f"    PW:  {pw_path}")
        
        return cas_path, pw_path
    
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
        """Extract grid quality metrics from 2D domains using Pointwise Examine"""
        self._print_step(12,"Extract grid quality metrics")
        
        metrics = {
            'quad_cell_count': None,
            'skew_equiangle_max': None,
            'area_ratio_max': None,
            'aspect_ratio_max': None,
            'first_cell_height_m': self.first_cell_height_m,
        }
        
        try:
            # Total quad cells
            quad_count = (self.domains['inner'].getQuadrangleCellCount() + 
                        self.domains['outer'].getQuadrangleCellCount())
            metrics['quad_cell_count'] = quad_count
            
            # Domain Skew (Equiangle deviation)
            with self.pw.Examine("DomainSkewEquiangle") as exam:
                exam.addEntity((self.domains['inner'], self.domains['outer']))
                exam.examine()
                metrics['skew_equiangle_max'] = exam.getMaximum()
            
            # Domain Area Ratio
            with self.pw.Examine("DomainAreaRatio") as exam:
                exam.addEntity((self.domains['inner'], self.domains['outer']))
                exam.examine()
                metrics['area_ratio_max'] = exam.getMaximum()
            
            # Domain Aspect Ratio
            with self.pw.Examine("DomainAspectRatio") as exam:
                exam.addEntity((self.domains['inner'], self.domains['outer']))
                exam.examine()
                metrics['aspect_ratio_max'] = exam.getMaximum()
            
            if self.verbose:
                print(f"  Grid quality metrics:")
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