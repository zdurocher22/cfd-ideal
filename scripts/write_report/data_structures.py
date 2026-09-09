"""
data_structures.py

Unified data container for CFD run results.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# TECPLOT DATA STRUCTURES (Unified FVS + wvars containers)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class NodalData:
    """Nodal coordinate data (x, y, z)."""
    x: np.ndarray       # Shape: (n_x,) for 1D or (n_x, n_y) for 2D
    y: np.ndarray
    z: np.ndarray


@dataclass
class CellCenteredData:
    """Cell-centered coordinates + field variables."""
    x: np.ndarray       # Calculated from nodal coordinates
    y: np.ndarray
    z: np.ndarray
    variables: Dict[str, np.ndarray] = field(default_factory=dict)  # 'pressure', 'temperature', 'blt', etc.


@dataclass
class WallVariablesContainer:
    """wvars.dat: wall-aligned 1D data (cell-centered on wall)."""
    nodal: NodalData                    # (n_x,) nodal coordinates
    cell_centered: CellCenteredData     # (n_x-1,) cell-centered data + calculated centers


@dataclass
class FVSContainer:
    """fvs.dat: structured 2D grid data."""
    nodal: NodalData                    # (n_x, n_y) nodal coordinates
    cell_centered: CellCenteredData     # (n_x-1, n_y-1) cell-centered field data


@dataclass
class AllTecplotData:
    """
    Unified container for all tecplot data (wvars + fvs).
    
    Contains nodal and cell-centered data with explicit separation.
    All cell center coordinates are calculated and included.
    """
    wvars: WallVariablesContainer
    fvs: FVSContainer
    
    # Metadata (non-derivable)
    variable_names: List[str] = field(default_factory=list)
    num_nodal_variables: int = 0
    num_cell_centered_variables: int = 0
    
    # Derived/special data
    distance_from_wall: Optional[np.ndarray] = None  # (n_x, n_y) nodal: perpendicular distance to wall
    field_statistics: Dict[str, 'StatisticsSummary'] = field(default_factory=dict)
    inner_layers_mask: Optional[np.ndarray] = None    # (n_x, n_y) nodal: boolean mask for layer identification
    
    def to_dict(self) -> Dict:
        """Convert to serializable dict (excludes numpy arrays)."""
        return {
            'variable_names': self.variable_names,
            'num_nodal_variables': self.num_nodal_variables,
            'num_cell_centered_variables': self.num_cell_centered_variables,
            'field_statistics': {
                name: stats.to_dict() 
                for name, stats in self.field_statistics.items()
            },
        }


# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class StatisticsSummary:
    """Summary statistics for a single variable."""
    min: float
    max: float
    mean: Optional[float] = None
    std: Optional[float] = None
    location_of_max: Optional[tuple] = None  # (x, y) or (x, y, z)
    
    def to_dict(self):
        """Convert to serializable dict."""
        return {
            'min': float(self.min),
            'max': float(self.max),
            'mean': float(self.mean) if self.mean else None,
            'std': float(self.std) if self.std else None,
            'location_of_max': self.location_of_max,
        }


@dataclass
class ConvergenceResults:
    """Convergence metrics and plots."""
    final_residual: Optional[float] = None
    converged: bool = False
    n_iterations: int = 0
    cfl_final: Optional[float] = None
    
    # Force/moment summaries
    forces: Dict[str, float] = field(default_factory=dict)  # {'x': val, 'y': val, 'z': val}
    moments: Dict[str, float] = field(default_factory=dict)
    
    # Matplotlib figure objects
    figures: Dict[str, Any] = field(default_factory=dict)  # {'residual': fig1, 'forces': fig2, ...}
    
    def to_dict(self):
        """Convert to serializable dict (excludes figure objects)."""
        return {
            'final_residual': float(self.final_residual) if self.final_residual else None,
            'converged': str(self.converged),
            'n_iterations': self.n_iterations,
            'cfl_final': float(self.cfl_final) if self.cfl_final else None,
            'forces': {k: float(v) for k, v in self.forces.items()},
            'moments': {k: float(v) for k, v in self.moments.items()},
        }


@dataclass
class WallQuantitiesResults:
    """Wall variable measurements and plots."""
    x_coords: Optional[np.ndarray] = None
    
    # Per-variable statistics: {'pressure': StatisticsSummary, 'heat_flux': StatisticsSummary, ...}
    statistics: Dict[str, StatisticsSummary] = field(default_factory=dict)
    
    # Matplotlib figure objects
    figures: Dict[str, Any] = field(default_factory=dict)
    
    n_points: int = 0

    bl_node_counts: Optional[np.ndarray] = None
    wall_x_coords: Optional[np.ndarray] = None
    
    def to_dict(self):
        """Convert to serializable dict."""
        return {
            'n_points': self.n_points,
            'statistics': {
                name: stats.to_dict()
                for name, stats in self.statistics.items()
            },
        }


@dataclass
class FieldContourPlot:
    """Single field contour plot metadata."""
    variable: str
    variable_index: Optional[int] = None
    colormap: str = 'Modern'
    image_path: Optional[Path] = None
    
    # Summary stats extracted from field
    statistics: Optional[StatisticsSummary] = None
    
    def to_dict(self):
        """Convert to serializable dict."""
        return {
            'variable': self.variable,
            'variable_index': self.variable_index,
            'colormap': self.colormap,
            'image_path': str(self.image_path) if self.image_path else None,
            'statistics': self.statistics.to_dict() if self.statistics else None,
        }


@dataclass
class FieldContoursResults:
    """Field contour plots and grid information."""
    plots: List[FieldContourPlot] = field(default_factory=list)
    
    # Grid info
    n_cells: Optional[int] = None
    n_nodes: Optional[int] = None
    n_dims: Optional[int] = None  # 2 or 3
    
    # Matplotlib figure objects (for grid visualization, etc.)
    figures: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self):
        """Convert to serializable dict."""
        return {
            'plots': [p.to_dict() for p in self.plots],
            'grid_info': {
                'n_cells': self.n_cells,
                'n_nodes': self.n_nodes,
                'n_dims': self.n_dims,
            },
        }


@dataclass
class LineProfileResults:
    """Streamline profile data and generated figures."""
    line_path: Optional[Path] = None
    variables: Dict[str, np.ndarray] = field(default_factory=dict)
    figures: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            'line_path': str(self.line_path) if self.line_path else None,
            'variables': list(self.variables.keys()),
        }

@dataclass
class ComputationStats:
    """SLURM job runtime and computational efficiency metrics."""
    # From SLURM file
    num_processors: Optional[int] = None
    total_time_value: Optional[float] = None
    total_time_units: Optional[str] = None
    
    # Computed metrics
    core_hours: Optional[float] = None
    core_hours_per_cell: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert to serializable dict."""
        return {
            'num_processors': self.num_processors,
            'total_time_value': self.total_time_value,
            'total_time_units': self.total_time_units,
            'core_hours': self.core_hours,
            'core_hours_per_cell': self.core_hours_per_cell,
        }

@dataclass
class GridGenerationDetails:
    """Grid generation seed values and quality metrics."""
    # Seed values (from case_seed.yaml)
    inner_layers: Optional[int] = None
    outer_layers: Optional[int] = None
    flowwise_points: Optional[int] = None
    nose_spacing: Optional[float] = None
    shock_spacing: Optional[float] = None
    target_yplus: Optional[float] = None
    downstream_growth_factor_body: Optional[float] = None
    downstream_growth_factor_shock: Optional[float] = None
    first_cell_height: Optional[float] = None
    
    # Quality metrics (from grid_metrics.json)
    total_cells: Optional[int] = None
    max_equiangle_skewness: Optional[float] = None
    max_area_ratio: Optional[float] = None
    max_aspect_ratio: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert to serializable dict."""
        return {
            'seed_values': {
                'inner_layers': self.inner_layers,
                'outer_layers': self.outer_layers,
                'flowwise_points': self.flowwise_points,
                'nose_spacing': self.nose_spacing,
                'shock_spacing': self.shock_spacing,
                'target_yplus': self.target_yplus,
                'downstream_growth_factor_body': self.downstream_growth_factor_body,
                'downstream_growth_factor_shock': self.downstream_growth_factor_shock,
                'first_cell_height': self.first_cell_height,
            },
            'quality_metrics': {
                'total_cells': self.total_cells,
                'max_equiangle_skewness': self.max_equiangle_skewness,
                'max_area_ratio': self.max_area_ratio,
                'max_aspect_ratio': self.max_aspect_ratio,
            }
        }

@dataclass
class CFDRunResults:
    """
    Unified container for all CFD run results.
    
    This is the main data structure passed between report generation stages.
    """
    
    # Metadata
    run_name: str = 'CFD Run'
    case_dir: Path = field(default_factory=Path)
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Input file
    input_file_content: Optional[str] = None  # ← ADD THIS

    # Grid information
    grid_info: Dict[str, Any] = field(default_factory=dict)
    grid_generation: GridGenerationDetails = field(default_factory=GridGenerationDetails)
    comp_stats: ComputationStats = field(default_factory=ComputationStats)
    
    # Convergence results
    convergence: ConvergenceResults = field(default_factory=ConvergenceResults)
    
    # Wall quantities
    wall_quantities: WallQuantitiesResults = field(default_factory=WallQuantitiesResults)
    
    # Field contours
    field_contours: FieldContoursResults = field(default_factory=FieldContoursResults)

    # Line profiles
    line_profiles: LineProfileResults = field(default_factory=LineProfileResults)
    
    # Trailing edge probes
    trailing_edge_probes: Optional[Dict[str, Any]] = None
    
    # Tecplot data (unified wvars + fvs container)
    tecplot_data: Optional[AllTecplotData] = None
    
    # Output paths
    report_output_dir: Optional[Path] = None
    
    def to_dict(self) -> Dict:
        """
        Convert to serializable dict (excludes matplotlib figure objects).

        Use this for stats.json export.
        """
        return {
            'metadata': {
            'run_name': self.run_name,
            'case_dir': str(self.case_dir),
            'timestamp': self.timestamp.isoformat(),
        },
        'grid_generation': self.grid_generation.to_dict(),
        'comp_stats': self.comp_stats.to_dict(),
        'grid_info': self.grid_info,
        'convergence': self.convergence.to_dict(),
        'wall_quantities': self.wall_quantities.to_dict(),
        'field_contours': self.field_contours.to_dict(),
        'line_profiles': self.line_profiles.to_dict(),
        }
    
    def save_stats_json(self, output_path: Path):
        """
        Export results to JSON file for later comparison/analysis.
        
        Args:
            output_path: Where to save stats.json
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        
        print(f'Saved stats to: {output_path}')
    
    @classmethod
    def load_stats_json(cls, json_path: Path) -> Dict:
        """
        Load stats.json from a previous run (for comparisons).
        
        Args:
            json_path: Path to stats.json
            
        Returns:
            Dict with deserialized stats
        """
        with open(json_path) as f:
            return json.load(f)