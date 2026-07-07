# scripts/core/validators.py

from pydantic import BaseModel, Field, root_validator, validator
from typing import Optional, List
from enum import Enum

class FreestreamConditions(BaseModel):
    altitude_m: float = Field(..., description="Altitude in meters")
    mach: Optional[float] = Field(None, description="Freestream Mach number")
    mach_number: Optional[float] = Field(None, description="Freestream Mach number")
    atmosphere_model: str = "nrlmsise00"
    
    # Atmospheric lookups (computed)
    temperature_k: Optional[float] = None
    pressure_pa: Optional[float] = None
    velocity_ms: Optional[float] = None
    reynolds_per_m: Optional[float] = None

    @root_validator(pre=True)
    def normalize_mach(cls, values):
        mach = values.get("mach")
        mach_number = values.get("mach_number")

        if mach is None and mach_number is None:
            raise ValueError("Either mach or mach_number must be provided")
        if mach is None and mach_number is not None:
            values["mach"] = mach_number
        elif mach_number is None and mach is not None:
            values["mach_number"] = mach
        return values

class PhysicsSettings(BaseModel):
    ivisc: int = Field(1, description="Viscous flag: 0=inviscid, 1=viscous")
    ivib: int = 0
    ichem: int = 0
    itrb: int = 0
    ivmod: int = 1
    idmod: int = 0

class SolverSettings(BaseModel):
    nstop: int = Field(..., description="Max iterations")
    impl: int = 2
    ibase: int = 0
    idiss_g: int = 0
    iorder: int = 2
    iuem: int = 3
    kbl: int = 2
    cfl_schedule: List[List[float]] = Field(
        default=[[0, 0.01], [50, 0.05], [100, 0.1], [150, 0.3], 
                 [200, 0.5], [250, 1.0], [300, 2.0], [400, 4.0], [500, 8.0]],
        description="List of [iteration, cfl] pairs"
    )

class GridParameters(BaseModel):
    # Point counts
    x_points: int = Field(..., description="Flow-wise connector points")
    y_points: int = Field(..., description="Normal-to-body connector points")
    shock_to_body_points: int = Field(..., description="Points between shock and body")
    shock_to_edge_points: int = Field(..., description="Points between shock and edge")
    
    # Spacing
    body_nose_spacing: float = Field(..., description="Point density at nose (m)")
    shock_spacing: float = Field(..., description="Point density at shock (m)")
    
    # Shock refinement
    shock_refine: bool = Field(False, description="Enable shock mesh refinement")
    shock_scale_x: float = 1.01
    shock_scale_y: float = 1.2
    shock_scale_z: float = 1.0

class RAMCGeometry(BaseModel):
    nose_radius_m: float = Field(..., description="Nose radius (m)")
    total_length_m: float = Field(..., description="Total length (m)")
    cone_angle_deg: float = Field(..., description="Cone half-angle (degrees)")

class BoundaryLayerSettings(BaseModel):
    """Settings for viscous boundary layer calculation"""
    enabled: bool = True
    wall_temperature_k: float = 270.0
    reference_temperature_method: str = "wilson"  # or "eckert"
    initial_theta_m: Optional[float] = None  # Auto-estimate if None

class CaseSeed(BaseModel):
    case_name: str = Field(..., description="Case identifier")
    description: str = ""
    
    freestream: FreestreamConditions
    physics: PhysicsSettings
    solver: SolverSettings
    grid: GridParameters
    geometry: RAMCGeometry
    boundary_layer: BoundaryLayerSettings = BoundaryLayerSettings()
    
    @validator('case_name')
    def validate_case_name(cls, v):
        assert len(v) > 0 and v.replace('_', '').isalnum(), "Invalid case_name"
        return v
    
    @validator('grid')
    def validate_grid(cls, v):
        assert v.x_points > 0 and v.y_points > 0, "Grid points must be positive"
        return v