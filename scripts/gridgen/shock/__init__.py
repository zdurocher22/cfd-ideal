# scripts/gridgen/shock/__init__.py

"""
Shock extraction from inviscid CFD run.

Workflow:
    1. Extract Mach isosurface from fvs.dat
    2. Extract 2D shock curve at z=0 plane
    3. Smooth and extend curve to domain boundaries
    4. Sample discrete points for Pointwise grid generation
"""

from .extractor import MachIsosurfaceExtractor
from .curve_2d import ShockCurve2DExtractor, SmoothedShockCurve

__all__ = [
    'MachIsosurfaceExtractor',
    'ShockCurve2DExtractor',
    'SmoothedShockCurve',
]