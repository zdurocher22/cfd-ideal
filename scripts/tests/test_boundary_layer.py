# scripts/tests/test_boundary_layer.py

"""
Unit tests for boundary layer module.
"""

import pytest
import numpy as np
from pathlib import Path

from gridgen.boundary_layer import (
    sutherland_viscosity,
    reference_temperature_ratio,
    shape_parameters,
    BLEdgeData,
    integrate_bl,
    AirProperties,
)


class TestPhysics:
    """Test physical models"""
    
    def test_sutherland_viscosity_reference_point(self):
        """At reference temperature, viscosity should match reference value"""
        props = AirProperties()
        mu = sutherland_viscosity(props.sutherland_temp, props)
        assert np.isclose(mu, props.sutherland_viscosity, rtol=1e-9)
    
    def test_sutherland_viscosity_monotonic(self):
        """Viscosity increases with temperature"""
        props = AirProperties()
        T = np.array([200, 300, 400, 500])
        mu = sutherland_viscosity(T, props)
        assert np.all(np.diff(mu) > 0)
    
    def test_reference_temperature_wilson_method(self):
        """Test Wilson reference temperature at known points"""
        M = np.array([0.0, 5.0, 10.0])
        T = np.array([288.0, 200.0, 150.0])
        T_w = 300.0
        
        T_ratio = reference_temperature_ratio(M, T, T_w, method="wilson")
        
        # At M=0, should reduce to simple formula
        expected_m0 = 1.0 + 0.481 * (T_w / T[0] - 1.0)
        assert np.isclose(T_ratio[0], expected_m0, rtol=1e-6)
    
    def test_shape_parameters(self):
        """Test shape factor correlations"""
        T_ratio = np.array([1.0, 1.5, 2.0])
        delta_theta, H = shape_parameters(T_ratio)
        
        # Check Van Driest relationship: δ/θ - H = 6.41
        diff = delta_theta - H
        assert np.allclose(diff, 6.41, rtol=1e-3)


class TestBLEdgeData:
    """Test edge data container"""
    
    def test_valid_edge_data(self):
        """Valid edge data should initialize without error"""
        x = np.linspace(0, 1, 100)
        BL_edge = BLEdgeData(
            x=x,
            r=np.ones_like(x) * 0.1,
            u1=np.ones_like(x) * 1000,
            rho1=np.ones_like(x) * 1.0,
            T1=np.ones_like(x) * 250,
            p1=np.ones_like(x) * 10000,
        )
        assert len(BL_edge) == 100
    
    def test_edge_data_validates_monotonicity(self):
        """x must be strictly increasing"""
        x = np.array([0, 1, 0.5, 2])  # Non-monotonic
        
        with pytest.raises(ValueError, match="strictly increasing"):
            BLEdgeData(
                x=x,
                r=np.ones_like(x),
                u1=np.ones_like(x),
                rho1=np.ones_like(x),
                T1=np.ones_like(x),
                p1=np.ones_like(x),
            )
    
    def test_mach_number_auto_computed(self):
        """Mach number should be computed if not provided"""
        x = np.linspace(0, 1, 10)
        data = BLEdgeData(
            x=x,
            r=np.ones_like(x) * 0.1,
            u1=np.ones_like(x) * 1000,
            rho1=np.ones_like(x) * 1.0,
            T1=np.ones_like(x) * 250,
            p1=np.ones_like(x) * 10000,
        )
        
        assert data.M1 is not None
        assert len(data.M1) == len(x)
        assert np.all(data.M1 > 0)


class TestBLIntegration:
    """Test BL integration"""
    
    @pytest.fixture
    def hypersonic_case(self):
        """Typical hypersonic BL case"""
        x = np.linspace(0.01, 0.5, 100)
        u1 = np.ones_like(x) * 3000  # 3 km/s
        T1 = np.ones_like(x) * 250  # 250 K
        
        return BLEdgeData(
            x=x,
            r=np.linspace(0.001, 0.05, 100),
            u1=u1,
            rho1=np.ones_like(x) * 0.5,
            T1=T1,
            p1=np.ones_like(x) * 5000,
        )
    
    def test_integration_produces_finite_results(self, hypersonic_case):
        """Integration should produce finite, positive results"""
        result = integrate_bl(hypersonic_case, T_wall=300)
        
        assert np.all(np.isfinite(result.theta))
        assert np.all(np.isfinite(result.delta))
        assert np.all(result.theta > 0)
        assert np.all(result.delta > result.delta_star)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])