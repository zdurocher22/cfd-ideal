# scripts/gridgen/boundary_layer/__init__.py

"""
Compressible laminar boundary layer solver for hypersonic flows.

This module computes BL properties from CFD output (wvars.dat):
    - Displacement thickness δ*
    - Momentum thickness θ
    - Skin friction coefficient cf
    - Stanton number (heat transfer)
    - Shape factor H
    - Reference temperature effects

Main workflow:
    1. WvarsReader: Parse US3D wvars.dat output
    2. BoundaryLayerSolver: Compute BL properties via ODE integration
    3. BLDiagnostics: Generate plots and statistics

Example:
    >>> from gridgen.boundary_layer import BoundaryLayerSolver
    >>> solver = BoundaryLayerSolver("wvars.dat", wall_temperature_k=270.0)
    >>> result = solver.solve()
    >>> solver.save_results()
    >>> print(result)

Key Classes:
    - BLEdgeData: Input edge conditions
    - BLResult: Computed BL properties
    - WvarsReader: Parse US3D output format
    - BoundaryLayerSolver: Main orchestrator
    - BLDiagnostics: Visualization
"""

from .wvars_reader import WvarsReader
from .compressible_bl import (
    integrate_bl,
    BLEdgeData,
    BLResult,
    AirProperties,
    sutherland_viscosity,
    reference_temperature_ratio,
    shape_parameters,
    compute_cf,
    stanton_number,
)
from .bl_solver import BoundaryLayerSolver
from .diagnostics import BLDiagnostics

__version__ = "1.0.0"

__all__ = [
    # Main classes
    'WvarsReader',
    'BoundaryLayerSolver',
    'BLDiagnostics',
    
    # Integration
    'integrate_bl',
    
    # Data containers
    'BLEdgeData',
    'BLResult',
    
    # Physical models
    'AirProperties',
    'sutherland_viscosity',
    'reference_temperature_ratio',
    'shape_parameters',
    'compute_cf',
    'stanton_number',
]