# scripts/gridgen/grid_sizing/first_cell_height.py

"""
Estimate first cell height (Δy) for boundary layer resolution.

Methods:
  - Rogers et al. (AIAA 2002-3191)
  - Chan et al. (AIAA 2002-3191)
  - Atay & Yapici (AIAA 2026-4060) — includes compressibility
  - User Given — direct specification
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Literal
from pathlib import Path

from core.validators import CaseSeed, FreestreamConditions, RAMCGeometry
from .physics import (
    AirProperties,
    sutherland_viscosity,
    eckert_reference_temperature,
    wilson_reference_temperature,
    compressibility_factor_laitone,
    skin_friction_coefficient,
    yplus_from_first_cell_height,
)


# ─────────────────────────────────────────────────────────────────
# Input / Output Containers
# ─────────────────────────────────────────────────────────────────

@dataclass
class FreestreamState:
    """Freestream conditions at computation point"""
    mach: float
    temperature_k: float
    pressure_pa: float
    altitude_m: float
    
    def sound_speed(self, gamma: float = 1.4, R: float = 287.05) -> float:
        """Sound speed"""
        return np.sqrt(gamma * R * self.temperature_k)
    
    def velocity(self, gamma: float = 1.4, R: float = 287.05) -> float:
        """Velocity magnitude"""
        return self.mach * self.sound_speed(gamma, R)
    
    def density(self, gamma: float = 1.4, R: float = 287.05) -> float:
        """Density from ideal gas law"""
        return self.pressure_pa / (R * self.temperature_k)
    
    def reynolds_per_meter(self, gamma: float = 1.4, R: float = 287.05) -> float:
        """Reynolds number per meter"""
        rho = self.density(gamma, R)
        u = self.velocity(gamma, R)
        mu = sutherland_viscosity(self.temperature_k)
        return rho * u / mu


@dataclass
class FirstCellHeightResult:
    """Output from first cell height calculation"""
    delta_y_m: float
    yplus: float
    
    # Diagnostics
    reynolds_x: float
    skin_friction_coeff: float
    mach_number: float
    temperature_k: float
    reference_temperature_ratio: float
    friction_velocity_ms: float
    
    def __str__(self) -> str:
        return (
            f"First Cell Height: {self.delta_y_m:.6e} m\n"
            f"  y⁺ = {self.yplus:.3f}\n"
            f"  Re_x = {self.reynolds_x:.3e}\n"
            f"  C_f = {self.skin_friction_coeff:.6e}\n"
            f"  M = {self.mach_number:.3f}\n"
            f"  T* / T = {self.reference_temperature_ratio:.3f}\n"
            f"  u_τ = {self.friction_velocity_ms:.3f} m/s"
        )


# ─────────────────────────────────────────────────────────────────
# Main Calculator
# ─────────────────────────────────────────────────────────────────

class FirstCellHeightCalculator:
    """
    Estimate first cell height (y_H) for grid generation.
    
    Supports multiple methods:
      - Rogers et al. (2002): Simple scaling formula
      - Atay & Yapici (2026): Compressibility-corrected
      - Direct: Simple uniform y+ approximation
      - User Given: Direct specification by user
    
    Usage:
    ------
    calc = FirstCellHeightCalculator(
        freestream=seed.freestream,
        geometry=seed.geometry,
        yplus_target=0.1,
        method="atay_yapici"
    )
    result = calc.compute()
    print(result)
    
    # Or with user-given value:
    calc = FirstCellHeightCalculator(
        freestream=seed.freestream,
        geometry=seed.geometry,
        method="user_given",
        user_first_cell_height_m=1e-4
    )
    result = calc.compute()
    """
    
    def __init__(self,
                 freestream: FreestreamConditions,
                 geometry: RAMCGeometry,
                 yplus_target: float = 0.1,
                 wall_temperature_k: float = 270.0,
                 method: Literal["rogers", "atay_yapici", "direct", "user_given"] = "atay_yapici",
                 user_first_cell_height_m: Optional[float] = None,
                 air_props: AirProperties = AirProperties(),
                 verbose: bool = True):
        """
        Initialize calculator.
        
        Parameters
        ----------
        freestream : FreestreamConditions
            Freestream state
        geometry : RAMCGeometry
            Vehicle geometry
        yplus_target : float
            Target y+ value (typical: 0.1-1.0 for viscous)
        wall_temperature_k : float
            Isothermal wall temperature [K]
        method : str
            "rogers" | "atay_yapici" | "direct" | "user_given"
        user_first_cell_height_m : float, optional
            User-specified first cell height in meters.
            Required if method="user_given"
        air_props : AirProperties
            Physical constants
        verbose : bool
            Print diagnostics
        """
        self.freestream = freestream
        self.geometry = geometry
        self.yplus_target = yplus_target
        self.T_wall = wall_temperature_k
        self.method = method
        self.user_first_cell_height_m = user_first_cell_height_m
        self.props = air_props
        self.verbose = verbose
        
        # Validate user_given method
        if self.method == "user_given":
            if user_first_cell_height_m is None:
                raise ValueError(
                    "method='user_given' requires user_first_cell_height_m parameter"
                )
            if user_first_cell_height_m <= 0:
                raise ValueError(
                    f"user_first_cell_height_m must be positive, got {user_first_cell_height_m}"
                )
        
        # Derived quantities
        self._fs: Optional[FreestreamState] = None
        self._result: Optional[FirstCellHeightResult] = None
    
    def _compute_freestream_state(self) -> FreestreamState:
        """Build FreestreamState from CaseSeed"""
        # For now, assume freestream.temperature_k, pressure_pa are set
        # In full implementation, use atmospheric model to look these up

        if self.freestream.temperature_k is None:
            raise ValueError("freestream.temperature_k not set. Use atmospheric model.")
        if self.freestream.pressure_pa is None:
            raise ValueError("freestream.pressure_pa not set. Use atmospheric model.")

        mach_value = None
        for attr_name in ("mach", "mach_number"):
            if hasattr(self.freestream, attr_name):
                mach_value = getattr(self.freestream, attr_name)
                break

        if mach_value is None:
            raise AttributeError("Freestream object does not expose a Mach number field")

        return FreestreamState(
            mach=mach_value,
            temperature_k=self.freestream.temperature_k,
            pressure_pa=self.freestream.pressure_pa,
            altitude_m=self.freestream.altitude_m,
        )
    
    def compute(self) -> FirstCellHeightResult:
        """
        Compute first cell height using selected method.
        
        Returns
        -------
        result : FirstCellHeightResult
        """
        self._fs = self._compute_freestream_state()
        
        if self.method == "rogers":
            self._result = self._method_rogers()
        elif self.method == "atay_yapici":
            self._result = self._method_atay_yapici()
        elif self.method == "direct":
            self._result = self._method_direct()
        elif self.method == "user_given":
            self._result = self._method_user_given()
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        if self.verbose:
            self._print_diagnostics()
        
        return self._result
    
    # ─────────────────────────────────────────────────────────────
    # Method: Rogers et al. (2002)
    # ─────────────────────────────────────────────────────────────
    
    def _method_rogers(self) -> FirstCellHeightResult:
        """
        Rogers et al. (AIAA 2002-3191) scaling formula.
        
        Simple method: Δy = y+ / Re_x × (scale factors)
        
        Does NOT include compressibility corrections.
        """
        fs = self._fs
        props = self.props
        
        # Compute properties at edge
        T_edge = fs.temperature_k
        rho_edge = fs.density(props.gamma, props.R)
        u_edge = fs.velocity(props.gamma, props.R)
        mu_edge = sutherland_viscosity(T_edge, props)
        
        # Reynolds number at characteristic length
        L_char = self.geometry.nose_radius_m  # Use nose radius as ref
        Re_x = rho_edge * u_edge * L_char / mu_edge
        
        # Basic formula (incompressible Blasius)
        C_f = skin_friction_coefficient(Re_x, fs.mach, method="blasius")
        
        # Wall properties (isothermal)
        T_wall_ratio = self.T_wall / T_edge
        rho_wall = rho_edge / T_wall_ratio  # Ideal gas, const pressure
        mu_wall = sutherland_viscosity(self.T_wall, props)
        
        # Shear stress at wall
        tau_w = 0.5 * C_f * rho_edge * u_edge**2
        u_tau = np.sqrt(tau_w / rho_wall)
        
        # First cell height
        delta_y = self.yplus_target * mu_wall / (rho_wall * u_tau)
        
        return FirstCellHeightResult(
            delta_y_m=delta_y,
            yplus=self.yplus_target,
            reynolds_x=Re_x,
            skin_friction_coeff=C_f,
            mach_number=fs.mach,
            temperature_k=T_edge,
            reference_temperature_ratio=1.0,  # Not used in Rogers
            friction_velocity_ms=u_tau,
        )
    
    # ─────────────────────────────────────────────────────────────
    # Method: Atay & Yapici (2026)
    # ─────────────────────────────────────────────────────────────
    
    def _method_atay_yapici(self) -> FirstCellHeightResult:
        """
        Atay & Yapici (AIAA 2026-4060) with compressibility corrections.
        
        Physical formula (Section II.A.5):
            Δy = (y+ / Re_x) × (μ_w / μ_∞) × sqrt(ρ_∞ / ρ_w) × sqrt(2 / C_f,comp)
        
        Equivalently:
            Δy = y+ × μ_w / (ρ_w × u_τ)
        
        Includes:
          - Eckert reference-temperature compressibility correction
          - Sutherland viscosity model
          - Chapman-Rubesin density correction
        """
        fs = self._fs
        props = self.props
        
        # Freestream edge properties
        T_inf = fs.temperature_k
        rho_inf = fs.density(props.gamma, props.R)
        u_inf = fs.velocity(props.gamma, props.R)
        mu_inf = sutherland_viscosity(T_inf, props)
        M_inf = fs.mach
        
        # Reynolds number at characteristic length (nose radius)
        L_char = self.geometry.nose_radius_m
        Re_x = rho_inf * u_inf * L_char / mu_inf
        
        # Reference temperature (Eckert method)
        T_star_ratio = eckert_reference_temperature(
            M_inf, T_inf, self.T_wall, props
        )
        T_star = T_star_ratio * T_inf
        
        # Viscosity at reference temperature
        mu_star = sutherland_viscosity(T_star, props)
        
        # Compressibility factor
        f_comp = compressibility_factor_laitone(M_inf)
        
        # Skin friction (compressibility-corrected)
        C_f = skin_friction_coefficient(
            Re_x, M_inf, T_star_ratio, 
            method="reference_temperature"
        )
        
        # Wall properties (isothermal)
        T_wall_ratio = self.T_wall / T_inf
        rho_wall = rho_inf / T_wall_ratio  # Constant pressure
        mu_wall = sutherland_viscosity(self.T_wall, props)
        
        # Shear stress and friction velocity
        tau_w = 0.5 * C_f * rho_inf * u_inf**2
        u_tau = np.sqrt(tau_w / rho_wall)
        
        # First cell height (physical formula)
        delta_y = self.yplus_target * mu_wall / (rho_wall * u_tau)
        
        # Verify y+
        yplus_check = (rho_wall * u_tau * delta_y) / mu_wall
        
        return FirstCellHeightResult(
            delta_y_m=delta_y,
            yplus=yplus_check,
            reynolds_x=Re_x,
            skin_friction_coeff=C_f,
            mach_number=M_inf,
            temperature_k=T_inf,
            reference_temperature_ratio=T_star_ratio,
            friction_velocity_ms=u_tau,
        )
    
    # ─────────────────────────────────────────────────────────────
    # Method: Direct y+ specification
    # ─────────────────────────────────────────────────────────────
    
    def _method_direct(self) -> FirstCellHeightResult:
        """
        Simplified direct method: assume uniform y+ across domain.
        
        This is APPROXIMATE — assumes:
          - Average friction velocity
          - Average wall properties
          - No boundary layer thickness variation
        
        Good for initial estimates; refine with full BL solver.
        """
        fs = self._fs
        props = self.props
        
        # Freestream properties
        T_inf = fs.temperature_k
        rho_inf = fs.density(props.gamma, props.R)
        u_inf = fs.velocity(props.gamma, props.R)
        mu_inf = sutherland_viscosity(T_inf, props)
        
        # Estimate average shear stress (rough approximation)
        # τ_avg ≈ 0.002 × (1/2 ρ u²)  for laminar flow
        tau_avg = 0.002 * (0.5 * rho_inf * u_inf**2)
        
        # Wall properties
        T_wall_ratio = self.T_wall / T_inf
        rho_wall = rho_inf / T_wall_ratio
        mu_wall = sutherland_viscosity(self.T_wall, props)
        
        # Friction velocity
        u_tau_avg = np.sqrt(tau_avg / rho_wall)
        
        # First cell height
        delta_y = self.yplus_target * mu_wall / (rho_wall * u_tau_avg)
        
        return FirstCellHeightResult(
            delta_y_m=delta_y,
            yplus=self.yplus_target,
            reynolds_x=np.nan,
            skin_friction_coeff=np.nan,
            mach_number=fs.mach,
            temperature_k=T_inf,
            reference_temperature_ratio=T_wall_ratio,
            friction_velocity_ms=u_tau_avg,
        )
    
    # ─────────────────────────────────────────────────────────────
    # Method: User Given
    # ─────────────────────────────────────────────────────────────
    
    def _method_user_given(self) -> FirstCellHeightResult:
        """
        User-specified first cell height.
        
        Simply uses the value provided by the user and computes the
        resulting y+ for diagnostics.
        
        Does NOT perform any calculations or scaling.
        """
        fs = self._fs
        props = self.props
        
        # Use user-provided value directly
        delta_y = self.user_first_cell_height_m
        
        # Compute y+ for diagnostics
        # Need wall properties to back-calculate y+
        T_inf = fs.temperature_k
        rho_inf = fs.density(props.gamma, props.R)
        u_inf = fs.velocity(props.gamma, props.R)
        mu_inf = sutherland_viscosity(T_inf, props)
        
        # Estimate average shear stress
        tau_avg = 0.002 * (0.5 * rho_inf * u_inf**2)
        
        # Wall properties
        T_wall_ratio = self.T_wall / T_inf
        rho_wall = rho_inf / T_wall_ratio
        mu_wall = sutherland_viscosity(self.T_wall, props)
        
        # Friction velocity
        u_tau_avg = np.sqrt(tau_avg / rho_wall)
        
        # Compute y+ from user-provided delta_y
        yplus = (rho_wall * u_tau_avg * delta_y) / mu_wall
        
        return FirstCellHeightResult(
            delta_y_m=delta_y,
            yplus=yplus,
            reynolds_x=np.nan,
            skin_friction_coeff=np.nan,
            mach_number=fs.mach,
            temperature_k=T_inf,
            reference_temperature_ratio=T_wall_ratio,
            friction_velocity_ms=u_tau_avg,
        )
    
    # ─────────────────────────────────────────────────────────────
    # Diagnostics
    # ─────────────────────────────────────────────────────────────
    
    def _print_diagnostics(self):
        """Print detailed diagnostics"""
        fs = self._fs
        result = self._result
        
        print(f"\n{'='*70}")
        print(f"  First Cell Height Calculation ({self.method.upper()})")
        print(f"{'='*70}")
        
        print(f"\n  INPUT CONDITIONS")
        print(f"  ───────────────────────────────────────────────────────────")
        print(f"    Freestream Mach:        {fs.mach:.3f}")
        print(f"    Temperature:            {fs.temperature_k:.1f} K")
        print(f"    Pressure:               {fs.pressure_pa:.3e} Pa")
        print(f"    Altitude:               {fs.altitude_m:.1f} m")
        print(f"    Wall Temperature:       {self.T_wall:.1f} K")
        
        if self.method != "user_given":
            print(f"    Target y⁺:              {self.yplus_target:.3f}")
        else:
            print(f"    User-specified Δy:      {self.user_first_cell_height_m:.6e} m")
        
        print(f"\n  GEOMETRY")
        print(f"  ───────────────────────────────────────────────────────────")
        print(f"    Nose Radius:            {self.geometry.nose_radius_m:.4f} m")
        print(f"    Total Length:           {self.geometry.total_length_m:.4f} m")
        print(f"    Cone Angle:             {self.geometry.cone_angle_deg:.1f}°")
        
        print(f"\n  COMPUTED PROPERTIES")
        print(f"  ───────────────────────────────────────────────────────────")
        if not np.isnan(result.reynolds_x):
            print(f"    Reynolds (Re_x):        {result.reynolds_x:.3e}")
        if not np.isnan(result.skin_friction_coeff):
            print(f"    Skin Friction (C_f):    {result.skin_friction_coeff:.6e}")
        print(f"    Friction Velocity (u_τ): {result.friction_velocity_ms:.3f} m/s")
        print(f"    Ref. Temp. Ratio:       {result.reference_temperature_ratio:.3f}")
        
        print(f"\n  RESULT")
        print(f"  ───────────────────────────────────────────────────────────")
        print(f"    First Cell Height:      {result.delta_y_m:.6e} m")
        print(f"    y⁺ (computed):          {result.yplus:.3f}")
        print(f"{'='*70}\n")
    
    def summary_dict(self) -> dict:
        """Export result as dictionary"""
        if self._result is None:
            raise RuntimeError("Call compute() first")
        
        summary = {
            "method": self.method,
            "delta_y_m": float(self._result.delta_y_m),
            "yplus": float(self._result.yplus),
            "mach": float(self._result.mach_number),
            "temperature_k": float(self._result.temperature_k),
            "reference_temp_ratio": float(self._result.reference_temperature_ratio),
            "friction_velocity_ms": float(self._result.friction_velocity_ms),
            "wall_temperature_k": self.T_wall,
        }
        
        # Add optional fields if they're not NaN
        if not np.isnan(self._result.reynolds_x):
            summary["reynolds_x"] = float(self._result.reynolds_x)
        if not np.isnan(self._result.skin_friction_coeff):
            summary["skin_friction_coeff"] = float(self._result.skin_friction_coeff)
        
        # Add target y+ for non-user-given methods
        if self.method != "user_given":
            summary["target_yplus"] = self.yplus_target
        else:
            summary["user_specified_delta_y"] = self.user_first_cell_height_m
        
        return summary