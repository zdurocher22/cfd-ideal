# scripts/gridgen/grid_sizing/physics.py

"""
Physical constants and compressible boundary layer formulas
for hypersonic grid spacing.
"""

import numpy as np
from typing import NamedTuple

# ─────────────────────────────────────────────────────────────────
# Physical Constants
# ─────────────────────────────────────────────────────────────────

class AirProperties(NamedTuple):
    """Standard air properties"""
    gamma: float = 1.4               # Specific heat ratio
    R: float = 287.05                # Specific gas constant [J/(kg·K)]
    prandtl: float = 0.72            # Prandtl number
    prandtl_turbulent: float = 0.9   # Turbulent Prandtl number
    sutherland_temp: float = 273.15  # Reference temperature [K]
    sutherland_viscosity: float = 1.716e-5  # Reference viscosity [Pa·s]
    sutherland_constant: float = 110.4      # Sutherland constant [K]


# ─────────────────────────────────────────────────────────────────
# Viscosity Models
# ─────────────────────────────────────────────────────────────────

def sutherland_viscosity(T: np.ndarray, 
                        props: AirProperties = AirProperties()) -> np.ndarray:
    """
    Dynamic viscosity via Sutherland's law.
    
    Valid for air from ~100 K to ~2000 K.
    Above ~2000 K, real-gas effects dominate and this breaks down.
    
    Parameters
    ----------
    T : np.ndarray or float
        Temperature [K]
    props : AirProperties
        Physical constants
    
    Returns
    -------
    mu : np.ndarray or float
        Dynamic viscosity [Pa·s]
    
    References
    ----------
    - Sutherland, W. (1893). "The Viscosity of Gases and Molecular Force"
    - White, F. M. "Viscous Fluid Flow" (3rd ed.), McGraw-Hill
    """
    T = np.asarray(T, dtype=float)
    T_ref = props.sutherland_temp
    mu_ref = props.sutherland_viscosity
    S = props.sutherland_constant
    
    return mu_ref * (T / T_ref)**1.5 * (T_ref + S) / (T + S)


def power_law_viscosity(T: np.ndarray, exponent: float = 0.666) -> np.ndarray:
    """
    Power-law viscosity model: μ ~ T^n
    
    Simpler than Sutherland, sometimes used in estimates.
    Typical exponent: 0.666 (Chapman-Rubesin factor ≈ 1 at high T)
    """
    T_ref = 288.15
    mu_ref = 1.789e-5
    return mu_ref * (T / T_ref)**exponent


# ─────────────────────────────────────────────────────────────────
# Temperature Ratios (Reference Temperature Methods)
# ─────────────────────────────────────────────────────────────────

def eckert_reference_temperature(M: np.ndarray, 
                                  T_static: np.ndarray,
                                  T_wall: float,
                                  props: AirProperties = AirProperties()) -> np.ndarray:
    """
    Eckert reference-temperature ratio: T* / T_static
    
    Used to account for compressibility effects on skin friction.
    General form (valid for any Prandtl number):
    
        T* / T_∞ = 0.5 (1 + T_w/T_∞) + 0.22 (T_adiabatic/T_∞ - 1)
    
    where T_adiabatic = T_static × (1 + 0.2 M²)  for γ=1.4
    
    Parameters
    ----------
    M : np.ndarray
        Mach number
    T_static : np.ndarray
        Static temperature [K]
    T_wall : float
        Wall temperature [K]
    props : AirProperties
        Physical constants
    
    Returns
    -------
    T_ratio : np.ndarray
        T* / T_static (always > 1 for hypersonic flow)
    
    References
    ----------
    - Eckert, E. R. G. (1955). "Survey of Boundary Layer Research at High
      Free-Stream Temperatures". WADC TR 54-70
    - White & Christoph (1971). AIAA J. 9(6)
    """
    gamma = props.gamma
    
    # Adiabatic temperature ratio
    T_adiabatic_ratio = 1.0 + (gamma - 1) / 2 * M**2
    
    # Eckert formula (general Prandtl number)
    T_star_ratio = (0.5 * (1.0 + T_wall / T_static) + 
                    0.22 * (T_adiabatic_ratio - 1.0))
    
    return T_star_ratio


def wilson_reference_temperature(M: np.ndarray,
                                  T_static: np.ndarray,
                                  T_wall: float,
                                  props: AirProperties = AirProperties()) -> np.ndarray:
    """
    Wilson reference-temperature ratio: T' / T_∞
    
    Fitted to Van Driest's laminar compressible solutions.
    Specific for Pr = 0.75 (hypersonic laminar).
    
    Valid range: 0 ≤ M ≤ 20, 0.25 ≤ T_w/T_∞ ≤ 6.0
    
    Formula:
        T'/T_∞ = 1 + 0.076(γ-1)M² + 0.481(T_w/T_∞ - 1)
    
    Parameters
    ----------
    M : np.ndarray
        Mach number
    T_static : np.ndarray
        Static temperature [K]
    T_wall : float
        Wall temperature [K]
    props : AirProperties
        Physical constants
    
    Returns
    -------
    T_ratio : np.ndarray
        T' / T_static
    
    References
    ----------
    - Wilson, R. G. (1971). "Compressible Laminar Boundary Layer with
      Pressure Gradient at Hypersonic Mach Numbers". NASA TN D-6250
    """
    gamma = props.gamma
    T_ratio_wall = T_wall / T_static
    
    return (1.0 + 0.076 * (gamma - 1) * M**2 + 
            0.481 * (T_ratio_wall - 1.0))


# ─────────────────────────────────────────────────────────────────
# Compressibility Factors
# ─────────────────────────────────────────────────────────────────

def compressibility_factor_laitone(M: np.ndarray) -> np.ndarray:
    """
    Laitone compressibility factor for skin friction.
    
    Correction to incompressible friction coefficient:
        C_f,comp = C_f,0 / (1 + 0.1157 M²)
    
    Therefore: f_comp = 1 + 0.1157 M²
    
    This is the density-ratio corrected form (valid up to M ≈ 5).
    """
    return 1.0 + 0.1157 * M**2


def compressibility_factor_van_driest(M: np.ndarray, 
                                       gamma: float = 1.4) -> np.ndarray:
    """
    Van Driest compressibility factor.
    
    More accurate for higher Mach numbers (M > 5):
        f_vD = sqrt(1 + 0.2 M²) / (1 + 0.2 M²)
    
    Reduces to Laitone at M < 5.
    """
    term = 1.0 + 0.2 * M**2
    return np.sqrt(term) / term


# ─────────────────────────────────────────────────────────────────
# Skin Friction & Friction Velocity
# ─────────────────────────────────────────────────────────────────

def skin_friction_coefficient(Re_x: np.ndarray,
                              M: np.ndarray,
                              T_ratio: np.ndarray = None,
                              method: str = "laitone") -> np.ndarray:
    """
    Skin friction coefficient for compressible laminar flow.
    
    Three common models:
    
    1. Incompressible Blasius:
        C_f = 0.664 / sqrt(Re_x)
    
    2. Compressible (Laitone correction):
        C_f = 0.664 / (sqrt(Re_x) × f_comp)
        where f_comp = 1 + 0.1157 M²
    
    3. Compressible (Eckert reference-temperature):
        C_f = 0.664 / sqrt(Re_x*) × (ρ'/ρ_∞)(μ'/μ_∞)
    
    Parameters
    ----------
    Re_x : np.ndarray
        Reynolds number (ρ u x / μ)
    M : np.ndarray
        Mach number
    T_ratio : np.ndarray, optional
        T' / T_∞ (for reference-temperature method)
    method : str
        "blasius" | "laitone" | "reference_temperature"
    
    Returns
    -------
    C_f : np.ndarray
        Skin friction coefficient
    
    References
    ----------
    - Blasius, H. (1908). Doctoral dissertation, University of Göttingen
    - Laitone, L. (1947). J. Aero. Sci. 14(5): 221-228
    """
    if method == "blasius":
        return 0.664 / np.sqrt(np.maximum(Re_x, 1.0))
    
    elif method == "laitone":
        f_comp = compressibility_factor_laitone(M)
        return 0.664 / (np.sqrt(np.maximum(Re_x, 1.0)) * f_comp)
    
    elif method == "reference_temperature":
        if T_ratio is None:
            raise ValueError("T_ratio required for reference_temperature method")
        # Assume Chapman-Rubesin factor ≈ 1 for simplicity
        # (could also use sutherland viscosity ratios here)
        f_comp = compressibility_factor_laitone(M)
        return 0.664 / (np.sqrt(np.maximum(Re_x, 1.0)) * f_comp * T_ratio)
    
    else:
        raise ValueError(f"Unknown method: {method}")


def friction_velocity(tau_w: np.ndarray, 
                      rho_w: np.ndarray) -> np.ndarray:
    """
    Friction velocity from wall shear stress.
    
        u_τ = sqrt(τ_w / ρ_w)
    
    Parameters
    ----------
    tau_w : np.ndarray
        Wall shear stress [Pa]
    rho_w : np.ndarray
        Density at wall [kg/m³]
    
    Returns
    -------
    u_tau : np.ndarray
        Friction velocity [m/s]
    """
    return np.sqrt(np.maximum(tau_w / rho_w, 0.0))


def yplus_from_first_cell_height(delta_y: float,
                                  u_tau: float,
                                  mu_w: float,
                                  rho_w: float) -> float:
    """
    Compute y+ from first cell height.
    
        y+ = (ρ_w u_τ Δy) / μ_w
    
    Parameters
    ----------
    delta_y : float
        First cell height [m]
    u_tau : float
        Friction velocity [m/s]
    mu_w : float
        Dynamic viscosity at wall [Pa·s]
    rho_w : float
        Density at wall [kg/m³]
    
    Returns
    -------
    yplus : float
        Dimensionless wall distance
    """
    return (rho_w * u_tau * delta_y) / mu_w