# scripts/tests/test_first_cell_height.py

"""
Unit tests for first cell height calculation.
"""

import pytest
import numpy as np
from pathlib import Path
from types import SimpleNamespace

from gridgen.grid_sizing.physics import (
    sutherland_viscosity,
    eckert_reference_temperature,
    wilson_reference_temperature,
    compressibility_factor_laitone,
    skin_friction_coefficient,
    AirProperties,
)
from gridgen.grid_sizing.first_cell_height import (
    FirstCellHeightCalculator,
    FreestreamState,
)
from core.validators import FreestreamConditions, RAMCGeometry


class TestPhysics:
    """Test physical functions"""
    
    def test_sutherland_viscosity_at_reference(self):
        """Sutherland viscosity at reference temp should equal reference viscosity"""
        props = AirProperties()
        mu = sutherland_viscosity(props.sutherland_temp, props)
        assert np.isclose(mu, props.sutherland_viscosity, rtol=1e-6)
    
    def test_sutherland_viscosity_increases_with_temp(self):
        """Viscosity should increase with temperature"""
        props = AirProperties()
        T_low = 200
        T_high = 400
        mu_low = sutherland_viscosity(T_low, props)
        mu_high = sutherland_viscosity(T_high, props)
        assert mu_high > mu_low
    
    def test_eckert_reference_temperature_subsonic(self):
        """At M=0, T*/T should equal (1 + T_w/T)"""
        M = np.array([0.0])
        T = np.array([288.0])
        T_w = 300.0
        props = AirProperties()
        
        T_star_ratio = eckert_reference_temperature(M, T, T_w, props)
        # At M=0: T*/T = 0.5(1 + T_w/T) + 0.22(0) = 0.5(1 + 300/288)
        expected = 0.5 * (1.0 + T_w / T[0])
        assert np.isclose(T_star_ratio[0], expected, rtol=1e-6)
    
    def test_compressibility_factor_at_zero_mach(self):
        """At M=0, f_comp should equal 1"""
        M = np.array([0.0])
        f = compressibility_factor_laitone(M)
        assert np.isclose(f[0], 1.0)
    
    def test_compressibility_factor_increases_with_mach(self):
        """f_comp should increase with Mach"""
        M = np.array([0.5, 5.0, 15.0])
        f = compressibility_factor_laitone(M)
        assert np.all(np.diff(f) > 0)


class TestFreestreamState:
    """Test FreestreamState helper"""
    
    def test_sound_speed(self):
        """Sound speed: a = sqrt(gamma * R * T)"""
        fs = FreestreamState(
            mach=5.0,
            temperature_k=250.0,
            pressure_pa=10000.0,
            altitude_m=30000.0,
        )
        a = fs.sound_speed()
        expected = np.sqrt(1.4 * 287.05 * 250.0)
        assert np.isclose(a, expected, rtol=1e-6)
    
    def test_velocity(self):
        """Velocity: u = M * a"""
        fs = FreestreamState(
            mach=5.0,
            temperature_k=250.0,
            pressure_pa=10000.0,
            altitude_m=30000.0,
        )
        u = fs.velocity()
        a = fs.sound_speed()
        assert np.isclose(u, 5.0 * a, rtol=1e-6)


class TestFirstCellHeightCalculator:
    """Test main calculator"""
    
    @pytest.fixture
    def typical_case(self):
        """Typical hypersonic case"""
        freestream = FreestreamConditions(
            altitude_m=30000.0,
            mach=23.9,
            temperature_k=254.0,
            pressure_pa=1226.0,
        )
        geometry = RAMCGeometry(
            nose_radius_m=0.1524,
            total_length_m=1.2954,
            cone_angle_deg=9.0,
        )
        return freestream, geometry
    
    def test_atay_yapici_produces_finite_result(self, typical_case):
        """Atay-Yapici method should produce finite positive y_H"""
        freestream, geometry = typical_case
        
        calculator = FirstCellHeightCalculator(
            freestream=freestream,
            geometry=geometry,
            yplus_target=0.1,
            wall_temperature_k=270.0,
            method="atay_yapici",
            verbose=False,
        )
        result = calculator.compute()
        
        assert result.delta_y_m > 0
        assert np.isfinite(result.delta_y_m)
        assert np.isfinite(result.yplus)
    
    def test_methods_produce_reasonable_results(self, typical_case):
        """All methods should give similar order-of-magnitude results"""
        freestream, geometry = typical_case
        
        results = {}
        for method in ["rogers", "atay_yapici"]:
            calc = FirstCellHeightCalculator(
                freestream=freestream,
                geometry=geometry,
                yplus_target=0.1,
                wall_temperature_k=270.0,
                method=method,
                verbose=False,
            )
            results[method] = calc.compute().delta_y_m
        
        # Results should be within an order of magnitude
        ratio = results["atay_yapici"] / results["rogers"]
        assert 0.1 < ratio < 10.0

    def test_accepts_freestream_with_mach_number_field(self):
        """Calculator should work with newer seed objects that expose mach_number."""
        freestream = SimpleNamespace(
            mach_number=5.0,
            temperature_k=250.0,
            pressure_pa=10000.0,
            altitude_m=30000.0,
        )
        geometry = SimpleNamespace(nose_radius_m=0.1524)

        calculator = FirstCellHeightCalculator(
            freestream=freestream,
            geometry=geometry,
            yplus_target=0.1,
            wall_temperature_k=270.0,
            method="direct",
            verbose=False,
        )

        result = calculator.compute()

        assert result.delta_y_m > 0
        assert np.isfinite(result.delta_y_m)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])