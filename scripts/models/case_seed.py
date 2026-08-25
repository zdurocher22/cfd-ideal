# scripts/models/case_seed.py

"""
CaseSeed data model: Complete specification of a CFD case.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import json
from enum import Enum


class AtmosphereModel(Enum):
    """Supported atmosphere models"""
    NRLMSISE00 = "nrlmsise00"
    SIMPLE = "simple"


class FirstCellHeightMethod(Enum):
    """Methods for computing first cell height"""
    ATAY_YAPICI = "atay_yapici"
    FIXED = "fixed"



@dataclass
class FreestreamConditions:
    """Atmospheric and flow conditions"""
    altitude_m: float
    mach_number: float
    atmosphere_model: str = "nrlmsise00"
    
    temperature_k: Optional[float] = None
    pressure_pa: Optional[float] = None
    velocity_ms: Optional[float] = None
    
    angle_of_attack_deg: float = 0.0
    angle_of_sideslip_deg: float = 0.0


@dataclass
class GeometryParameters:
    """Vehicle geometry (RAM-C specific)"""
    nose_radius_m: float
    total_length_m: float
    cone_angle_deg: float


@dataclass
class GridSizingParameters:
    """Grid generation parameters"""
    shock_offset_out_x: float
    shock_x_y_scale: float
    shock_offset_in_x_factor: float
    shock_spacing_start: float
    nose_spacing_wall: float
    boundary_layer_dim: int
    shock_outer_dim: int
    shock_inner_dim: int
    filler_dim: int

    extrusion_angle_deg: float = 6.0
    lengthwise_dim: int = 120
    inner_dim: int = 35
    outer_dim: int = 15
    
    first_cell_height_method: str = "atay_yapici"
    user_first_cell_height_m: float = 0.001
    bl_resize: float = 1.0


@dataclass
class PhysicsSettings:
    """Physics configuration"""
    ivisc: int = 0
    ivib: int = 0
    ichem: int = 0
    itrb: int = 0
    ivmod: int = 1
    idmod: int = 0


@dataclass
class SolverSettingsImportant:
    """Critical solver settings that affect solution"""
    nstop: int = 5000
    impl: int = 2
    ibase: int = 0
    idiss_g: int = 0
    iorder: int = 2
    iuem: int = 3
    kbl: int = 2
    
    cfl_schedule: List[Tuple[int, float]] = field(default_factory=lambda: [
        (0, 0.01),
        (50, 0.05),
        (100, 0.1),
        (150, 0.3),
        (200, 0.5),
        (250, 1.0),
        (300, 2.0),
        (400, 4.0),
        (500, 8.0),
    ])


@dataclass
class SolverSettingsDefault:
    """Solver settings usually left alone"""
    ires: int = 31
    nplot: int = 5000
    iconr: int = 0
    kmax: int = 6
    kmaxo: int = 4
    ikmod: int = -999
    icfl: int = 1
    dtfix: float = 0.0
    iman: int = 50
    npfac: int = 0
    npvol: int = 0
    cfl: float = 0.1
    epsj: float = 0.3
    wdis: float = 0.002


@dataclass
class BoundaryConditions:
    """Boundary condition configuration for US3D"""
    zone_init: int = 0
    zone_inflow: int = 4
    zone_outflow: int = 5
    zone_symmetry: int = 6
    zone_walls: int = 7
    
    inflow_vibrational_temperature_k: float = 187.0
    wall_temperature_k: float = 300.0


@dataclass
class SolverSettings:
    """Complete US3D solver configuration"""
    important: SolverSettingsImportant = field(default_factory=SolverSettingsImportant)
    default: SolverSettingsDefault = field(default_factory=SolverSettingsDefault)
    boundary_conditions: BoundaryConditions = field(default_factory=BoundaryConditions)
    gas_species: str = "Air"
    reference_case_path: str = ""                 # Path to directory containing reference fvs.dat and wvars.dat
    fvs_path: str = ""                             # Legacy path to fvs.dat, kept for backwards compatibility

@dataclass
class CaseMetadata:
    """Case identification and description"""
    description: str = ""
    tags: list = field(default_factory=list)
    # name is now derived from output_directory


@dataclass
class CaseSeed:
    """Complete case specification"""
    
    case: CaseMetadata
    freestream_conditions: FreestreamConditions
    geometry: GeometryParameters
    grid_sizing: GridSizingParameters
    physics: PhysicsSettings
    boundary_layer: Dict = field(default_factory=dict)
    solver: SolverSettings = field(default_factory=SolverSettings)
    
    # NEW: Store output directory path
    output_directory: str = ""
    
    @property
    def case_name(self) -> str:
        """
        Derive case name from output directory.
        
        Returns the name of the output directory (last path component).
        
        Returns
        -------
        str
            Case name derived from output directory path
        """
        return Path(self.output_directory).name
    
    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "CaseSeed":
        """Load CaseSeed from YAML file"""
        import yaml
        
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        return cls.from_dict(data)
    
    @classmethod
    def from_dict(cls, data: Dict) -> "CaseSeed":
        """Create CaseSeed from dictionary"""
        case_data = data['case']
        case = CaseMetadata(
            description=case_data.get('description', ''),
            tags=case_data.get('tags', [])
        )
        freestream = FreestreamConditions(**data['freestream_conditions'])
        geometry = GeometryParameters(**data['geometry'])
        grid_sizing = GridSizingParameters(**data['grid_sizing'])
        physics = PhysicsSettings(**data.get('physics', {}))
        boundary_layer = data.get('boundary_layer', {})
        
        # Solver settings
        solver_data = data.get('solver', {})
        important = SolverSettingsImportant(**solver_data.get('important', {}))
        default = SolverSettingsDefault(**solver_data.get('default', {}))
        bcs = BoundaryConditions(**solver_data.get('boundary_conditions', {}))
        solver = SolverSettings(
            important=important,
            default=default,
            boundary_conditions=bcs,
            gas_species=solver_data.get('gas_species', 'Air'),
            reference_case_path=solver_data.get('reference_case_path', '') or solver_data.get('fvs_path', ''),
            fvs_path=solver_data.get('fvs_path', '')
        )
        
        # Extract output directory from case
        output_directory = case_data.get('output_directory', '')
        
        return cls(
            case=case,
            freestream_conditions=freestream,
            geometry=geometry,
            grid_sizing=grid_sizing,
            physics=physics,
            boundary_layer=boundary_layer,
            solver=solver,
            output_directory=output_directory
        )
    
    def to_dict(self) -> Dict:
        """Convert CaseSeed to dictionary"""
        return {
            'case': {
                'description': self.case.description,
                'output_directory': self.output_directory,
                'tags': self.case.tags,
            },
            'freestream_conditions': {
                'altitude_m': self.freestream_conditions.altitude_m,
                'mach_number': self.freestream_conditions.mach_number,
                'atmosphere_model': self.freestream_conditions.atmosphere_model,
                'temperature_k': self.freestream_conditions.temperature_k,
                'pressure_pa': self.freestream_conditions.pressure_pa,
                'velocity_ms': self.freestream_conditions.velocity_ms,
                'angle_of_attack_deg': self.freestream_conditions.angle_of_attack_deg,
                'angle_of_sideslip_deg': self.freestream_conditions.angle_of_sideslip_deg,
            },
            'geometry': {
                'nose_radius_m': self.geometry.nose_radius_m,
                'total_length_m': self.geometry.total_length_m,
                'cone_angle_deg': self.geometry.cone_angle_deg,
            },
            'grid_sizing': {
                'shock_offset_out_x': self.grid_sizing.shock_offset_out_x,
                'shock_x_y_scale': self.grid_sizing.shock_x_y_scale,
                'shock_offset_in_x_factor': self.grid_sizing.shock_offset_in_x_factor,
                'shock_spacing_start': self.grid_sizing.shock_spacing_start,
                'nose_spacing_wall': self.grid_sizing.nose_spacing_wall,
                'boundary_layer_dim': self.grid_sizing.boundary_layer_dim,
                'shock_outer_dim': self.grid_sizing.shock_outer_dim,
                'shock_inner_dim': self.grid_sizing.shock_inner_dim,
                'filler_dim': self.grid_sizing.filler_dim,
                'extrusion_angle_deg': self.grid_sizing.extrusion_angle_deg,
                'lengthwise_dim': self.grid_sizing.lengthwise_dim,
                'inner_dim': self.grid_sizing.inner_dim,
                'outer_dim': self.grid_sizing.outer_dim,
                'first_cell_height_method': self.grid_sizing.first_cell_height_method,
                'user_first_cell_height_m': self.grid_sizing.user_first_cell_height_m,
                'bl_resize': self.grid_sizing.bl_resize,
            },
            'physics': {
                'ivisc': self.physics.ivisc,
                'ivib': self.physics.ivib,
                'ichem': self.physics.ichem,
                'itrb': self.physics.itrb,
                'ivmod': self.physics.ivmod,
                'idmod': self.physics.idmod,
            },
            'boundary_layer': self.boundary_layer,
            'solver': {
                'important': {
                    'nstop': self.solver.important.nstop,
                    'impl': self.solver.important.impl,
                    'ibase': self.solver.important.ibase,
                    'idiss_g': self.solver.important.idiss_g,
                    'iorder': self.solver.important.iorder,
                    'iuem': self.solver.important.iuem,
                    'kbl': self.solver.important.kbl,
                    'cfl_schedule': self.solver.important.cfl_schedule,
                },
                'default': {
                    'ires': self.solver.default.ires,
                    'nplot': self.solver.default.nplot,
                    'iconr': self.solver.default.iconr,
                    'kmax': self.solver.default.kmax,
                    'kmaxo': self.solver.default.kmaxo,
                    'ikmod': self.solver.default.ikmod,
                    'icfl': self.solver.default.icfl,
                    'dtfix': self.solver.default.dtfix,
                    'iman': self.solver.default.iman,
                    'npfac': self.solver.default.npfac,
                    'npvol': self.solver.default.npvol,
                    'cfl': self.solver.default.cfl,
                    'epsj': self.solver.default.epsj,
                    'wdis': self.solver.default.wdis,
                },
                'boundary_conditions': {
                    'zone_init': self.solver.boundary_conditions.zone_init,
                    'zone_inflow': self.solver.boundary_conditions.zone_inflow,
                    'zone_outflow': self.solver.boundary_conditions.zone_outflow,
                    'zone_symmetry': self.solver.boundary_conditions.zone_symmetry,
                    'zone_walls': self.solver.boundary_conditions.zone_walls,
                    'inflow_vibrational_temperature_k': self.solver.boundary_conditions.inflow_vibrational_temperature_k,
                    'wall_temperature_k': self.solver.boundary_conditions.wall_temperature_k,
                },
                'gas_species': self.solver.gas_species,
                'reference_case_path': self.solver.reference_case_path,
                'fvs_path': self.solver.fvs_path,
            },
        }
    
    def save_yaml(self, yaml_path: Path):
        """Save CaseSeed to YAML file"""
        import yaml
        
        data = self.to_dict()
        with open(yaml_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    
    def get_inflow_conditions(self) -> Dict[str, float]:
        """
        Get inflow boundary conditions from freestream and boundary conditions.
        
        Returns
        -------
        Dict with keys: density, temperature, vibrational_temperature, velocity
        """
        return {
            'density': self.freestream_conditions.pressure_pa / 
                      (287.05 * self.freestream_conditions.temperature_k),
            'temperature': self.freestream_conditions.temperature_k,
            'vibrational_temperature': self.solver.boundary_conditions.inflow_vibrational_temperature_k,
            'velocity': self.freestream_conditions.velocity_ms,
        }
    
    def validate(self) -> Dict[str, str]:
        """Validate case seed parameters"""
        errors = {}
        
        # Case validation
        if not self.output_directory:
            errors['output_directory'] = "Must be specified"
        elif not Path(self.output_directory).is_absolute():
            errors['output_directory'] = "Must be absolute path"
        
        # Geometry validation
        if self.geometry.nose_radius_m <= 0:
            errors['nose_radius_m'] = "Must be > 0"
        if self.geometry.total_length_m <= 0:
            errors['total_length_m'] = "Must be > 0"
        if not (0 < self.geometry.cone_angle_deg < 90):
            errors['cone_angle_deg'] = "Must be between 0 and 90 degrees"
        
        # Freestream validation
        if self.freestream_conditions.mach_number <= 0:
            errors['mach_number'] = "Must be > 0"
        if self.freestream_conditions.altitude_m < 0:
            errors['altitude_m'] = "Must be >= 0"
        
        # Grid sizing validation
        if self.grid_sizing.shock_offset_out_x < 0:
            errors['shock_offset_out_x'] = "Must be >= 0"
        if self.grid_sizing.shock_x_y_scale <= 0:
            errors['shock_x_y_scale'] = "Must be > 0"
        if self.grid_sizing.shock_offset_in_x_factor < 0:
            errors['shock_offset_in_x_factor'] = "Must be >= 0"
        if self.grid_sizing.shock_spacing_start <= 0:
            errors['shock_spacing_start'] = "Must be > 0"
        if self.grid_sizing.nose_spacing_wall <= 0:
            errors['nose_spacing_wall'] = "Must be > 0"
        if self.grid_sizing.boundary_layer_dim < 2:
            errors['boundary_layer_dim'] = "Must be >= 2"
        if self.grid_sizing.shock_outer_dim < 2:
            errors['shock_outer_dim'] = "Must be >= 2"
        if self.grid_sizing.shock_inner_dim < 2:
            errors['shock_inner_dim'] = "Must be >= 2"
        if self.grid_sizing.filler_dim < 2:
            errors['filler_dim'] = "Must be >= 2"
        if not (0 < self.grid_sizing.extrusion_angle_deg < 90):
            errors['extrusion_angle_deg'] = "Must be between 0 and 90 degrees"
        
        # Physics validation
        if self.physics.ivisc not in [0, 1]:
            errors['ivisc'] = "Must be 0 (inviscid) or 1 (viscous)"
        
        # Solver validation
        if self.solver.important.nstop <= 0:
            errors['nstop'] = "Must be > 0"
        if self.solver.important.impl not in [-3, -2, -1, 0, 1, 2]:
            errors['impl'] = "Must be -3, -2, -1, 0, 1, or 2"
        if self.solver.important.ibase not in [0, 1, 2, 3]:
            errors['ibase'] = "Must be 0, 1, 2, or 3"
        
        return errors