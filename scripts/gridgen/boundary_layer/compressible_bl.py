# scripts/gridgen/boundary_layer/compressible_bl.py

"""
General compressible laminar boundary layer integration.

Solves the incompressible momentum integral equation with compressibility
corrections via reference-temperature methods.

Governing equation:
    dθ/dx = cf/2 - θ × [P(x)]
    
    where P(x) = (2 + H - M1²)/u1 × du1/dx + (1/r) × dr/dx
    
Closure:
    - cf from Rubesin-Johnson reference temperature method
    - H from Van Driest/Wilson correlation
    - Valid for laminar, calorically perfect air

References:
    - Wilson, R. G. (1971). "Compressible Laminar Boundary Layer with
      Pressure Gradient at Hypersonic Mach Numbers". NASA TN D-6250
    - Atay & Yapici (2026). AIAA 2026-4060
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from dataclasses import dataclass, field
from typing import Optional, NamedTuple


# ─────────────────────────────────────────────────────────────────
# Physical Constants
# ─────────────────────────────────────────────────────────────────

class AirProperties(NamedTuple):
    """Standard air properties (calorically perfect gas)"""
    gamma: float = 1.4
    R: float = 287.05
    prandtl: float = 0.72
    sutherland_temp: float = 273.15
    sutherland_viscosity: float = 1.716e-5
    sutherland_constant: float = 110.4


# ─────────────────────────────────────────────────────────────────
# Viscosity Models
# ─────────────────────────────────────────────────────────────────

def sutherland_viscosity(T: np.ndarray, 
                        props: AirProperties = AirProperties()) -> np.ndarray:
    """
    Dynamic viscosity via Sutherland's law.
    
    Valid for air from ~100 K to ~2000 K.
    Above ~2000 K, real-gas effects dominate.
    
    Formula:
        μ(T) = μ_ref × (T/T_ref)^1.5 × (T_ref + S) / (T + S)
    
    Parameters
    ----------
    T : float or np.ndarray
        Temperature [K]
    props : AirProperties
        Physical constants
    
    Returns
    -------
    mu : float or np.ndarray
        Dynamic viscosity [Pa·s]
    """
    T = np.asarray(T, dtype=float)
    T_ref = props.sutherland_temp
    mu_ref = props.sutherland_viscosity
    S = props.sutherland_constant
    
    return mu_ref * (T / T_ref)**1.5 * (T_ref + S) / (T + S)


# ─────────────────────────────────────────────────────────────────
# Reference Temperature Methods
# ─────────────────────────────────────────────────────────────────

def reference_temperature_ratio(M1: np.ndarray,
                                 T1: np.ndarray,
                                 Tw: float,
                                 method: str = "wilson",
                                 props: AirProperties = AirProperties()) -> np.ndarray:
    """
    Reference temperature ratio T'/T1 for compressibility correction.
    
    Two common methods:
    
    1. Wilson (Pr=0.75, hypersonic laminar):
        T'/T1 = 1 + 0.076(γ-1)M² + 0.481(Tw/T1 - 1)
        Valid: 0 ≤ M ≤ 20, 0.25 ≤ Tw/T1 ≤ 6.0
    
    2. Eckert (general Prandtl):
        T*/T_∞ = 0.5(1 + Tw/T_∞) + 0.22(T_adiabatic/T_∞ - 1)
    
    Parameters
    ----------
    M1 : np.ndarray
        Edge Mach number
    T1 : np.ndarray
        Edge static temperature [K]
    Tw : float
        Wall temperature [K]
    method : str
        "wilson" | "eckert"
    props : AirProperties
        Physical constants
    
    Returns
    -------
    T_ratio : np.ndarray
        Reference temperature ratio
    """
    M1 = np.asarray(M1, dtype=float)
    T1 = np.asarray(T1, dtype=float)
    
    if method == "wilson":
        # Wilson (Pr=0.75)
        temp_ratio = 1.0 + ((props.gamma - 1) / 2) * (props.prandtl**(1/3)) * M1**2
        viscosity_ratio = (temp_ratio**(3/2)) * (1 + props.sutherland_constant / T1) / \
                         (temp_ratio + props.sutherland_constant / T1)
        return (1.0 + 0.076 * (props.gamma - 1) * M1**2 + 
                0.481 * (Tw / T1 - 1.0))
    
    elif method == "eckert":
        # Eckert
        T_adiabatic_ratio = 1.0 + (props.gamma - 1) / 2 * M1**2
        return (0.5 * (1.0 + Tw / T1) + 0.22 * (T_adiabatic_ratio - 1.0))
    
    else:
        raise ValueError(f"Unknown method: {method}")


def shape_parameters(T_ratio: np.ndarray) -> tuple:
    """
    Wilson shape factors: δ/θ and H = δ*/θ
    
    Fitted to Van Driest's laminar compressible flat-plate solutions.
    
    Equations (Wilson, Eq. 5-6):
        δ/θ = 6.10 T' + 2.90
        H = 6.10 T' - 3.51
    
    Key property (Wilson, Eq. 7):
        (δ/θ) - H = 6.41 = constant
    
    This linearization makes the ODE analytically tractable.
    
    Parameters
    ----------
    T_ratio : np.ndarray
        T'/T1 (reference temperature ratio)
    
    Returns
    -------
    delta_over_theta : np.ndarray
        Boundary layer thickness / momentum thickness
    H : np.ndarray
        Shape factor δ*/θ
    """
    delta_over_theta = 6.10 * T_ratio + 2.90
    H = 6.10 * T_ratio - 3.51
    return delta_over_theta, H


def compute_cf(theta: np.ndarray,
               rho1: np.ndarray,
               u1: np.ndarray,
               mu1: np.ndarray,
               T_ratio: np.ndarray,
               T1: np.ndarray,
               props: AirProperties = AirProperties()) -> np.ndarray:
    """
    Rubesin-Johnson reference temperature skin friction.
    
    Formula (Wilson, Eq. 3):
        cf = 0.441 × C / Re_θ
    
    where C = (ρ'μ')/(ρ1μ1) is the Chapman-Rubesin factor,
    and Re_θ = ρ1 u1 θ / μ1
    
    Parameters
    ----------
    theta : np.ndarray
        Momentum thickness [m]
    rho1 : np.ndarray
        Edge density [kg/m³]
    u1 : np.ndarray
        Edge velocity [m/s]
    mu1 : np.ndarray
        Edge viscosity [Pa·s]
    T_ratio : np.ndarray
        T'/T1 (reference temperature ratio)
    T1 : np.ndarray
        Edge temperature [K]
    props : AirProperties
        Physical constants
    
    Returns
    -------
    cf : np.ndarray
        Skin friction coefficient
    """
    T_prime = T_ratio * T1
    mu_prime = sutherland_viscosity(T_prime, props)
    
    # Chapman-Rubesin factor (at constant pressure: ρ'/ρ1 = T1/T')
    rho_ratio = 1.0 / T_ratio
    mu_ratio = mu_prime / mu1
    C = rho_ratio * mu_ratio
    
    Re_theta = rho1 * u1 * np.maximum(theta, 1e-20) / mu1
    cf = 0.441 * C / np.maximum(Re_theta, 1e-20)
    
    return cf


def stanton_number(cf: np.ndarray, 
                   prandtl: float = 0.72) -> np.ndarray:
    """
    Reynolds analogy for heat transfer.
    
    Formula (valid for Pr ≈ 0.7-1.0):
        St = cf / (2 Pr^(2/3))
    
    Parameters
    ----------
    cf : np.ndarray
        Skin friction coefficient
    prandtl : float
        Prandtl number
    
    Returns
    -------
    St : np.ndarray
        Stanton number (dimensionless heat transfer)
    """
    return cf / (2.0 * prandtl**(2.0/3.0))


# ─────────────────────────────────────────────────────────────────
# Data Containers
# ─────────────────────────────────────────────────────────────────

@dataclass
class BLEdgeData:
    """
    Inviscid edge conditions for BL computation.
    
    All arrays must have the same length and be strictly monotonic in x.
    """
    x: np.ndarray         # Surface distance [m]
    r: np.ndarray         # Radial coordinate [m]
    u1: np.ndarray        # Edge velocity [m/s]
    rho1: np.ndarray      # Edge density [kg/m³]
    T1: np.ndarray        # Edge static temperature [K]
    p1: np.ndarray        # Edge pressure [Pa]
    M1: Optional[np.ndarray] = None  # Mach number (computed if None)
    
    def __post_init__(self):
        """Validate and compute derived quantities"""
        # Convert to numpy arrays
        self.x = np.asarray(self.x, dtype=float)
        self.r = np.asarray(self.r, dtype=float)
        self.u1 = np.asarray(self.u1, dtype=float)
        self.rho1 = np.asarray(self.rho1, dtype=float)
        self.T1 = np.asarray(self.T1, dtype=float)
        self.p1 = np.asarray(self.p1, dtype=float)
        
        # Validate lengths
        n = len(self.x)
        assert len(self.r) == n, "All arrays must have same length"
        assert len(self.u1) == n
        assert len(self.rho1) == n
        assert len(self.T1) == n
        assert len(self.p1) == n
        
        # Validate monotonicity
        if not np.all(np.diff(self.x) > 0):
            raise ValueError("x must be strictly increasing")
        
        # Compute Mach if not provided
        if self.M1 is None:
            gamma = 1.4
            R = 287.05
            a = np.sqrt(gamma * R * self.T1)
            self.M1 = self.u1 / a
        else:
            self.M1 = np.asarray(self.M1, dtype=float)
    
    def __len__(self):
        return len(self.x)


@dataclass
class BLResult:
    """
    Computed laminar boundary layer properties.
    
    All arrays are on the same x-grid as input BLEdgeData.
    """
    x: np.ndarray          # Surface distance [m]
    theta: np.ndarray      # Momentum thickness [m]
    delta_star: np.ndarray # Displacement thickness [m]
    delta: np.ndarray      # BL thickness [m]
    cf: np.ndarray         # Skin friction coefficient
    St: np.ndarray         # Stanton number
    Re_theta: np.ndarray   # Momentum-thickness Reynolds number
    H: np.ndarray          # Shape factor δ*/θ
    T_ratio: np.ndarray    # Reference temperature ratio T'/T1
    
    def summary_string(self) -> str:
        """Print summary statistics"""
        lines = [
            '\n' + '='*60,
            '  BOUNDARY LAYER COMPUTATION RESULTS',
            '='*60,
            f'\n  {"Variable":<20}  {"min":>14}  {"max":>14}',
            '  ' + '-' * 54,
        ]
        
        for name, arr in [
            ('x', self.x),
            ('δ', self.delta),
            ('δ*', self.delta_star),
            ('θ', self.theta),
            ('Cf', self.cf),
            ('St', self.St),
            ('Reθ', self.Re_theta),
            ('H', self.H),
            ("T'/T1", self.T_ratio),
        ]:
            lines.append(f'  {name:<20}  {arr.min():>14.6g}  {arr.max():>14.6g}')
        
        lines.append('='*60 + '\n')
        return '\n'.join(lines)


# ─────────────────────────────────────────────────────────────────
# Integration
# ─────────────────────────────────────────────────────────────────

def integrate_bl(data: BLEdgeData,
                 T_wall: float,
                 theta0: Optional[float] = None,
                 gamma: float = 1.4,
                 R: float = 287.05,
                 rtol: float = 1e-8,
                 atol: float = 1e-14) -> BLResult:
    """
    Integrate compressible laminar boundary layer equations.
    
    Solves the momentum integral equation:
        dθ/dx = cf/2 - θ × P(x)
    
    where:
        P(x) = (2 + H - M1²)/u1 × du1/dx + (1/r) × dr/dx
    
    Parameters
    ----------
    data : BLEdgeData
        Inviscid edge conditions (from CFD)
    T_wall : float
        Isothermal wall temperature [K]
    theta0 : float, optional
        Initial momentum thickness [m].
        If None, estimated from Blasius flat-plate correlation.
    gamma : float
        Specific heat ratio
    R : float
        Specific gas constant [J/(kg·K)]
    rtol, atol : float
        ODE integrator tolerances
    
    Returns
    -------
    result : BLResult
        Boundary layer properties at each x station
    
    Raises
    ------
    ValueError
        If data is invalid (not monotonic, contains non-positive values, etc.)
    RuntimeError
        If ODE integration fails
    
    References
    ----------
    - Wilson, R. G. (1971). NASA TN D-6250
    - Atay & Yapici (2026). AIAA 2026-4060
    """
    props = AirProperties(gamma=gamma, R=R)
    
    x = data.x
    r = data.r
    u1 = data.u1
    rho1 = data.rho1
    T1 = data.T1
    M1 = data.M1
    
    # Validate edge data
    if np.any(u1 <= 0):
        raise ValueError("Edge velocity must be positive")
    if np.any(rho1 <= 0):
        raise ValueError("Edge density must be positive")
    if np.any(r <= 0):
        raise ValueError("Radial coordinate must be positive")
    
    # Build splines for smooth derivatives
    cs_u1 = CubicSpline(x, u1)
    cs_rho1 = CubicSpline(x, rho1)
    cs_r = CubicSpline(x, r)
    cs_T1 = CubicSpline(x, T1)
    cs_M1 = CubicSpline(x, M1)
    
    # Pre-compute reference temperatures and shape factors
    mu1 = sutherland_viscosity(T1, props)
    T_ratio = reference_temperature_ratio(M1, T1, T_wall, method="wilson", props=props)
    _, H_arr = shape_parameters(T_ratio)
    
    cs_H = CubicSpline(x, H_arr)
    cs_T_r = CubicSpline(x, T_ratio)
    
    # Initial condition
    if theta0 is None:
        # Blasius flat-plate estimate
        Re_x0 = rho1[0] * u1[0] * x[0] / mu1[0]
        theta0 = 0.664 * x[0] / np.sqrt(max(Re_x0, 1.0))
    
    # ODE function
    def dtheta_dx(x_val: float, z: list) -> list:
        """
        Momentum integral ODE.
        
        dθ/dx = cf/2 - θ × P(x)
        
        where P(x) = (2 + H - M1²)/u1 × du1/dx + (1/r) × dr/dx
        """
        theta_val = z[0]
        
        # Interpolate edge quantities
        u1_v = float(cs_u1(x_val))
        rho1_v = float(cs_rho1(x_val))
        T1_v = float(cs_T1(x_val))
        M1_v = float(cs_M1(x_val))
        r_v = float(cs_r(x_val))
        H_v = float(cs_H(x_val))
        T_rat_v = float(cs_T_r(x_val))
        
        # Derivatives
        du1_dx_v = float(cs_u1(x_val, 1))
        dr_dx_v = float(cs_r(x_val, 1))
        
        # Viscosity
        mu1_v = float(sutherland_viscosity(T1_v, props))
        
        # Skin friction
        T_prime = T_rat_v * T1_v
        mu_prime = float(sutherland_viscosity(T_prime, props))
        C = (mu_prime / mu1_v) / T_rat_v  # Chapman-Rubesin factor
        Re_theta = rho1_v * u1_v * max(theta_val, 1e-20) / mu1_v
        cf_v = 0.441 * C / max(Re_theta, 1e-20)
        
        # Pressure gradient + geometry (compressible von Kármán)
        P = ((2.0 + H_v - M1_v**2) / u1_v * du1_dx_v +
             (1.0 / r_v) * dr_dx_v)
        
        return [cf_v / 2.0 - theta_val * P]
    
    # Integrate
    sol = solve_ivp(
        fun=dtheta_dx,
        t_span=(x[0], x[-1]),
        y0=[theta0],
        t_eval=x,
        method='RK45',
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )
    
    if not sol.success:
        raise RuntimeError(f"BL integration failed: {sol.message}")
    
    theta = sol.y[0]
    
    # Post-process
    mu1 = sutherland_viscosity(T1, props)
    T_ratio = reference_temperature_ratio(M1, T1, T_wall, method="wilson", props=props)
    delta_over_theta, H = shape_parameters(T_ratio)
    
    delta_star = H * theta
    delta = delta_over_theta * theta
    cf = compute_cf(theta, rho1, u1, mu1, T_ratio, T1, props)
    St = stanton_number(cf, props.prandtl)
    Re_theta = rho1 * u1 * theta / mu1
    
    return BLResult(
        x=x,
        theta=theta,
        delta_star=delta_star,
        delta=delta,
        cf=cf,
        St=St,
        Re_theta=Re_theta,
        H=H,
        T_ratio=T_ratio,
    )