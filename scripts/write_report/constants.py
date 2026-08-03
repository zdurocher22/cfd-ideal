"""
constants.py

Consolidated variable metadata used across all plotting and analysis modules.
"""

# Variable metadata: (display_name, units)
VARIABLE_METADATA = {
    # Spatial coordinates
    'x':      ('x-coordinate',                'm'),
    'y':      ('y-coordinate',                'm'),
    'z':      ('z-coordinate',                'm'),
    
    # Density & thermodynamics
    'rho':    ('Density',                     'kg/m3'),
    't':      ('Temperature',                 'K'),
    'ttot':   ('Total Temperature',           'K'),
    'p':      ('Pressure',                    'Pa'),
    'ptot':   ('Total Pressure',              'Pa'),
    'ht':     ('Total Enthalpy',              'J/kg'),
    
    # Velocity components & magnitudes
    'u':      ('x-Velocity',                  'm/s'),
    'v':      ('y-Velocity',                  'm/s'),
    'w':      ('z-Velocity',                  'm/s'),
    'vmag':   ('Velocity Magnitude',          'm/s'),
    'm':      ('Mach Number',                 '-'),
    
    # Thermophysical properties
    'g':      ('Specific Heat Ratio gamma',       '-'),
    'cv':     ('Specific Heat (const. vol.)', 'J/(kg K)'),
    'cp':     ('Specific Heat (const. pres.)', 'J/(kg K)'),
    'mu':     ('Dynamic Viscosity',           'Pa s'),
    'kt':     ('Thermal Conductivity',        'W/(m K)'),
    
    # Wall quantities
    'qw':     ('Wall Heat Flux',              'W/m2'),
    'tauw':   ('Wall Shear Stress',           'Pa'),
    'ustar':  ('Friction Velocity',           'm/s'),
    'yplus':  ('y_plus (wall distance param.)',   '-'),
    
    # Boundary layer
    'delta':  ('Boundary Layer Thickness',    'm'),
    'disp':   ('Displacement Thickness',      'm'),
    'momt':   ('Momentum Thickness',          'm'),
    'vmedge': ('BL Edge Velocity',            'm/s'),
    'bl_node_counts': ('Number of Nodes in Boundary Layer', '-'),
}


def get_ylabel(varname: str) -> str:
    """
    Return formatted ylabel for a variable.
    
    Args:
        varname: variable key (e.g., 'rho', 'qw')
        
    Returns:
        Formatted string: "Display Name (units)"
    """
    if varname in VARIABLE_METADATA:
        name, units = VARIABLE_METADATA[varname]
        return f'{name}  ({units})'
    return varname


def get_units(varname: str) -> str:
    """Return just the units for a variable."""
    if varname in VARIABLE_METADATA:
        _, units = VARIABLE_METADATA[varname]
        return units
    return '-'


def get_display_name(varname: str) -> str:
    """Return just the display name for a variable."""
    if varname in VARIABLE_METADATA:
        name, _ = VARIABLE_METADATA[varname]
        return name
    return varname