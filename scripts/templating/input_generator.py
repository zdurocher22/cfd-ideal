# scripts/templating/input_generator.py

"""
Generate US3D input.inp file from CaseSeed configuration.

Produces formatted input file with sections:
  [CFD_SOLVER]   - Solver parameters
  [GAS_SPECIES]  - Gas model
  [CFD_BCS]      - Boundary conditions
  [MANAGE]       - CFL scheduling
"""

from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.case_seed import CaseSeed


class InputGenerator:
    """Generate US3D input.inp from CaseSeed"""
    
    def __init__(self, seed: CaseSeed):
        """
        Initialize generator.
        
        Parameters
        ----------
        seed : CaseSeed
            Case configuration with all solver parameters
        """
        self.seed = seed
    
    def render(self) -> str:
        """
        Render complete input.inp file.
        
        Returns
        -------
        str
            Formatted input.inp content
        """
        lines = []
        
        lines.append(self._render_cfd_solver())
        lines.append("")
        lines.append(self._render_gas_species())
        lines.append("")
        lines.append(self._render_cfd_bcs())
        lines.append("")
        lines.append(self._render_manage())
        
        return "\n".join(lines)
    
    def save(self, output_path: Path):
        """
        Save input.inp to file.
        
        Parameters
        ----------
        output_path : Path
            Path where to save input.inp
        """
        content = self.render()
        with open(output_path, 'w') as f:
            f.write(content)
    
    # ─────────────────────────────────────────────────────────────────────
    # SECTION RENDERERS
    # ─────────────────────────────────────────────────────────────────────
    
    def _render_cfd_solver(self) -> str:
        """Render [CFD_SOLVER] section"""
        lines = []
        
        lines.append("[CFD_SOLVER]")
        lines.append("!-----------------------------------------------------------------------")
        lines.append("! Input data for US3D-1.1")
        
        # Line 1: nstop, ires, nplot, iconr, impl, kmax, kmaxo
        lines.append("!   nstop      ires     nplot    iconr      impl       kmax    kmaxo")
        lines.append(f"    {self.seed.solver.important.nstop:<8} {self.seed.solver.default.ires:<8} {self.seed.solver.default.nplot:<8} {self.seed.solver.default.iconr:<8} {self.seed.solver.important.impl:<8} {self.seed.solver.default.kmax:<8} {self.seed.solver.default.kmaxo:<8}")
        lines.append("!")
        
        # Line 2: ivisc, ivib, ichem, itrb, ibase, idiss_g
        lines.append("!   ivisc      ivib     ichem     itrb     ibase    idiss_g")
        lines.append(f"        {self.seed.physics.ivisc:<8} {self.seed.physics.ivib:<8} {self.seed.physics.ichem:<8} {self.seed.physics.itrb:<8} {self.seed.solver.important.ibase:<8} {self.seed.solver.important.idiss_g:<8}")
        lines.append("!")
        
        # Line 3: ivmod, ikmod, idmod, UNUSED, icfl, dtfix
        lines.append("!   ivmod     ikmod     idmod   UNUSED      icfl      dtfix")
        lines.append(f"        {self.seed.physics.ivmod:<8} {self.seed.solver.default.ikmod:<8} {self.seed.physics.idmod:<8} 99 {self.seed.solver.default.icfl:<8} {self.seed.solver.default.dtfix}")
        lines.append("!")
        
        # Line 4: iorder, iuem, UNUSED, kbl, iman
        lines.append("!  iorder      iuem    UNUSED      kbl      iman")
        lines.append(f"        {self.seed.solver.important.iorder:<8} {self.seed.solver.important.iuem:<8} 99 {self.seed.solver.important.kbl:<8} {self.seed.solver.default.iman:<8}")
        lines.append("!")
        
        # Line 5: npfac, npvol
        lines.append("!   npfac     npvol")
        lines.append(f"        {self.seed.solver.default.npfac:<8} {self.seed.solver.default.npvol:<8}")
        lines.append("!")
        
        # Line 6: cfl, epsj, wdis
        lines.append("!     cfl      epsj      wdis")
        lines.append(f"   {self.seed.solver.default.cfl}d00       {self.seed.solver.default.epsj}      {self.seed.solver.default.wdis}d+0")
        lines.append("!-----------------------------------------------------------------------")
        lines.append("[/CFD_SOLVER]")
        
        return "\n".join(lines)
    
    def _render_gas_species(self) -> str:
        """Render [GAS_SPECIES] section"""
        lines = []
        
        lines.append("[GAS_SPECIES]")
        lines.append(self.seed.solver.gas_species)
        lines.append("[/GAS_SPECIES]")
        
        return "\n".join(lines)
    
    def _render_cfd_bcs(self) -> str:
        """Render [CFD_BCS] section"""
        lines = []
        
        lines.append("[CFD_BCS]")
        lines.append("!-----------------------------------------------------------------------")
        lines.append("! Boundary condition section")
        lines.append("!")
        lines.append("! zone    bcn    igrow   name         [parameters]  ...")
        lines.append("! ----    ----   -----   ----------   --------")
        
        bcs = self.seed.solver.boundary_conditions
        
        # Get inflow conditions from freestream + boundary_conditions
        inflow = self.seed.get_inflow_conditions()
        
        # Initialization zone (bcn=100)
        lines.append(f"  {bcs.zone_init:<2}        100     0     \"init\"        {inflow['density']:.3e} {inflow['temperature']:.0f} {inflow['vibrational_temperature']:.0f} {inflow['velocity']:.0f}")
        
        # Inflow zone (bcn=10)
        lines.append(f"  {bcs.zone_inflow:<2}         10     0     \"inflow\"      {inflow['density']:.3e} {inflow['temperature']:.0f} {inflow['vibrational_temperature']:.0f} {inflow['velocity']:.0f}")
        
        # Outflow zone (bcn=36)
        lines.append(f"  {bcs.zone_outflow:<2}         36     0     \"outflow-1\"")
        
        # Symmetry zone (bcn=7)
        lines.append(f"  {bcs.zone_symmetry:<2}          7      0     \"symmetry-2\"")
        
        # Wall zone (bcn=3, igrow=200)
        lines.append(f"  {bcs.zone_walls:<2}          3      200   \"walls\"       2 {bcs.wall_temperature_k:.0f}")
        
        lines.append("done")
        lines.append("!")
        lines.append("! Required mass fractions")
        lines.append("! -----------------------")
        lines.append("  \"inflow\"     Air:1.00000")
        lines.append("  \"init\"       Air:1.00000")
        lines.append("!")
        lines.append("! Required direction cosines")
        lines.append("! --------------------------")
        lines.append("  \"inflow\"     1.000000  0.000000  0.000000")
        lines.append("  \"init\"       1.000000  0.000000  0.000000")
        lines.append("!")
        lines.append("!-----------------------------------------------------------------------")
        lines.append("[/CFD_BCS]")
        
        return "\n".join(lines)
    
    def _render_manage(self) -> str:
        """Render [MANAGE] section with CFL scheduling"""
        lines = []
        
        lines.append("[MANAGE]")
        lines.append("!-----------------------------------------------------------------------")
        lines.append("! CFL ramping schedule")
        lines.append("!")
        lines.append(" cfl_list2")
        
        # Add CFL schedule from seed
        for iteration, cfl in self.seed.solver.important.cfl_schedule:
            lines.append(f" {iteration:<4} {cfl}")
        
        # Terminator
        lines.append(" -1, -1")
        
        lines.append("!-----------------------------------------------------------------------")
        lines.append("[/MANAGE]")
        
        return "\n".join(lines)


# Standalone usage
if __name__ == "__main__":
    import argparse
    from pathlib import Path
    
    parser = argparse.ArgumentParser(
        description="Generate US3D input.inp from case seed YAML"
    )
    parser.add_argument(
        "case_seed",
        type=Path,
        help="Path to case_seed.yaml"
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("input.inp"),
        help="Output file path (default: input.inp)"
    )
    
    args = parser.parse_args()
    
    # Load seed
    seed = CaseSeed.from_yaml(args.case_seed)
    
    # Generate input file
    generator = InputGenerator(seed)
    generator.save(args.output)
    
    print(f"✓ Generated {args.output.name}")
    print(f"\nPreview:")
    print("=" * 70)
    print(generator.render()[:500])
    print("...")
    print("=" * 70)