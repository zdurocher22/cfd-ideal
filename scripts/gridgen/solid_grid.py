from pointwise import GlyphClient
from pointwise.glyphapi import *
from pathlib import Path


#====================================================================
# POINTWISE setup
#====================================================================
# Note: this will consume a Pointwise license
def echo(line):
    print("Script: {0}".format(line), end='')  # Not Python 2.7 compatible

# Run
glf = GlyphClient(port=0, callback=echo)
# glf = GlyphClient(callback=echo)
# glf.connect()
pw = glf.get_glyphapi()  # Use the Glyph API for Python

# Allow error messages to be printed on the server
pw.Database._setVerbosity("Errors")
pw.Application._setVerbosity("Errors")

# Reset the server's workspace
pw.Application.setUndoMaximumLevels(10)
pw.Application.reset()
pw.Application.markUndoLevel("Journal Reset")
pw.Application.setCAESolver(("ANSYS","Fluent"),3)

#====================================================================
# Establish Grid Geometry
#====================================================================
# RAM C
RAMC_R = 0.1524    # blunt spherical nose radius   [meters]
RAMC_L = 1.2954         # length from nose to base      [meters]
RAMC_ANGLE = math.radians(9.0)   # cone angle      [radians]
RAMC_H = RAMC_R*math.cos(RAMC_ANGLE)+math.tan(RAMC_ANGLE)*(RAMC_L-RAMC_R*(1-math.sin(RAMC_ANGLE)))

# Shock scaling (scaling values for the shock-based outer boundary)
SHIELD_THICKNESS_START = 0.0295
SHIELD_THICKNESS_END = 0.0152

SCALE_X = (RAMC_L - SHIELD_THICKNESS_START) / RAMC_L
SCALE_Y = (RAMC_H - SHIELD_THICKNESS_END) / RAMC_H
SCALE_Z = 1


# See RamC_mesh_plan.pptx for details on points
pt1 = (0,0,0)
pt2 = (RAMC_L, RAMC_H, 0)
pt3 = (RAMC_L, RAMC_H - SHIELD_THICKNESS_END, 0)
pt4 = (RAMC_L, 0, 0)
pt5 = (RAMC_R, 0, 0)
pt6 = (SHIELD_THICKNESS_START, 0, 0)
pt7 = (RAMC_R - RAMC_R*math.sin(RAMC_ANGLE), RAMC_R*math.cos(RAMC_ANGLE), 0)


#====================================================================
# Build RAM C Geometry
#====================================================================
# set default connector node count
pw.Connector.setDefault("Dimension", 50)

print("\nBuilding RAM C Geometry")
print(f"Using given dimensions:")
print(f"  total length: {RAMC_L} meters")
print(f"  nose radius:  {RAMC_R} meters")
print(f"  cone angle:  {math.degrees(RAMC_ANGLE)} degrees")

with pw.Application.begin("Create") as creator:

    #====make the blunt nose (arc from center)======================
    bluntnose_seg = pw.SegmentCircle()
    # add the points
    bluntnose_seg.addPoint(pt1)
    bluntnose_seg.addPoint(pt5)
    bluntnose_seg.setEndAngle(81)
    bluntnose_seg.flipArc()
    # finish up creating the connector
    bluntnose_con = pw.Connector()
    bluntnose_con.addSegment(bluntnose_seg)
    bluntnose_con.calculateDimension()
    # get the position of the edge of our new arc
    # pt9 = bluntnose_seg.getPosition(1,arc=True)

    #====make the cone line (from blunt nose to base)===============
    cone_seg = pw.SegmentSpline()
    # add the points
    cone_seg.addPoint(pt7)
    cone_seg.addPoint(pt2)
    # finish up creating the connector
    cone_con = pw.Connector()
    cone_con.addSegment(cone_seg)
    cone_con.calculateDimension()


# join arc and cone line
pw.Connector.join((bluntnose_con,cone_con))

pw.Display.resetView("-Z")


#====make a copy of of the surface spline ============================
print("\nCopying SHOCK Spline")
pw.Application.setClipboard(bluntnose_con)
with pw.Application.begin("Paste") as paste_mode:
    inner_con = paste_mode.getEntities()[0]
    with pw.Application.begin("Modify", inner_con) as modify_mode:
        # Scale with anchor point (1.2954, 0, 0) and scale factors (1.01, 1.2, 1.2)
        transform = Transform.scaling([SCALE_X, SCALE_Y, SCALE_Z], anchor=pt4)
        pw.Entity.transform(transform, modify_mode.getEntities())


# ====================================================================
# Build symmetry boundary and outflow boundary
# ====================================================================
pw.Connector.setDefault("Dimension", 10)

with pw.Application.begin("Create") as creator:

    #====make symmetry boundary (straight line from nose forward)====
    print("\nBuilding Symmetry Boundary Splines")
    bottom = pw.SegmentSpline()
    # add the points
    bottom.addPoint(pt1)
    bottom.addPoint(pt6)
    # finish up creating the connector
    bottom_con = pw.Connector()
    bottom_con.addSegment(bottom)
    bottom_con.calculateDimension()


with pw.Application.begin("Create") as creator:

    #====make symmetry boundary (straight line from nose forward)====
    print("\nBuilding Symmetry Boundary Splines")
    right = pw.SegmentSpline()
    # add the points
    right.addPoint(pt2)
    right.addPoint(pt3)
    # finish up creating the connector
    right_con = pw.Connector()
    right_con.addSegment(right)
    right_con.calculateDimension()




#====================================================================
# Set connector point Dimension and Spacing
#====================================================================
LENGTHWISE_DIM = 200
SPANWISE_DIM = 15

print("\nAdjusting Points on Connectors")
#====Dimensions======================================================
bluntnose_con.setDimension(LENGTHWISE_DIM)
inner_con.setDimension(LENGTHWISE_DIM)
bottom_con.setDimension(SPANWISE_DIM)
right_con.setDimension(SPANWISE_DIM)
# #====Spacing=========================================================
WALL_SPACING = 0.0005 # minimum spacing at shock
NOSE_SPACING = 0.001   # minimum spacing at nose


# set tanh distributions to start out
with pw.Application.begin("Modify", bluntnose_con) as modify_mode:
    bluntnose_con.replaceDistribution(1,pw.DistributionTanh())
with pw.Application.begin("Modify", inner_con) as modify_mode:
    inner_con.replaceDistribution(1,pw.DistributionTanh())
with pw.Application.begin("Modify", bottom_con) as modify_mode:
    bottom_con.replaceDistribution(1,pw.DistributionTanh())
with pw.Application.begin("Modify", right_con) as modify_mode:
    right_con.replaceDistribution(1,pw.DistributionTanh())

# increase lengthwise point density near nose
with pw.Application.begin("Modify", bluntnose_con) as modify_mode:
    bluntnose_dist = bluntnose_con.getDistribution(1)
    bluntnose_dist.setBeginSpacing(NOSE_SPACING)
with pw.Application.begin("Modify", inner_con) as modify_mode:
    shock_dist = inner_con.getDistribution(1)
    shock_dist.setBeginSpacing(NOSE_SPACING*SCALE_Y*SCALE_X)
with pw.Application.begin("Modify", bottom_con) as modify_mode:
    shock_dist = bottom_con.getDistribution(1)
    shock_dist.setBeginSpacing(WALL_SPACING)
with pw.Application.begin("Modify", right_con) as modify_mode:
    shock_dist = bottom_con.getDistribution(1)
    shock_dist.setBeginSpacing(WALL_SPACING)

#====================================================================
# Make DOMAINs
#====================================================================
print("\nBuilding inner DOMAIN")
pw.Application.setGridPreference("Structured")
with pw.Application.begin("Create") as creator:
    edge1 = pw.Edge()
    edge1.addConnector(bluntnose_con)
    edge2 = pw.Edge()
    edge2.addConnector(bottom_con)
    edge3 = pw.Edge()
    edge3.addConnector(inner_con)
    edge4 = pw.Edge()
    edge4.addConnector(right_con)
    domain1 = pw.DomainStructured()
    domain1.addEdge(edge1)
    domain1.addEdge(edge2)
    domain1.addEdge(edge3)
    domain1.addEdge(edge4)

pw.Display.resetView("-Z")

#====================================================================
# Fix domain skewness
#====================================================================
with pw.Application.begin("EllipticSolver", (domain1)) as elliptic_solver:
    domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=1)
    domain1.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
    domain1.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=1)
    
    domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
    domain1.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
    domain1.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=2)

    domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=3)
    domain1.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=3)
    domain1.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)

    domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)
    domain1.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
    domain1.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=4)
    elliptic_solver.run(100)

pw.Display.resetView("-Z")

path_2d = r"C:\Users\zduro\cfd_locl\run_seeds\conjugate_heat_transfer\solid_2d.pw"

pw.Application.save(path_2d)


#====================================================================
# 3D view
#====================================================================
print("Making it 3D")
pw.Display.saveView( 1, ((0,0,0),(-0.4409684838488812, -0.4220298131317325, 2.2150250383878856e-16), (0.47239157315153324, 0.8616687474702704, 0.18540003033558364), 48.97643332383268, 2.372662360648117))
pw.Display.setViewName(1,"3D")
pw.Display.recallView(1)


#====================================================================
# Translate up, then rotate about x axis to create a 3D domain
#====================================================================
with pw.Application.begin("Modify", domain1) as modify_mode:
    transform = Transform.translation([0,0.001,0])
    pw.Entity.transform(transform, modify_mode.getEntities())

with pw.Application.begin("Create") as creator:
    face_unstructured = pw.FaceUnstructured.createFromDomains(domain1)
    face1 = face_unstructured[0]
    block1 = pw.BlockExtruded()
    block1.addFace(face1)

with pw.Application.begin("ExtrusionSolver", block1) as extrusion_mode:
    block1.setExtrusionSolverAttribute("Mode","Rotate")
    block1.setExtrusionSolverAttribute("RotateAxisStart",(1,0,0))
    block1.setExtrusionSolverAttribute("RotateAxisEnd",(-1,0,0))
    block1.setExtrusionSolverAttribute("RotateAngle",6)
    extrusion_mode.run(1)


#====================================================================
# Set Volume and Boundary Conditions
#====================================================================
print("setting boundary conditions")
wall_bc = pw.BoundaryCondition.create()
wall_bc.setName("wall")
wall_bc.setPhysicalType("Wall")
wall_bc.apply((block1,pw.GridEntity.getByName("dom-2")))

sym_bc = pw.BoundaryCondition.create()
sym_bc.setName("sym")
sym_bc.setPhysicalType("Symmetry")
sym_bc.apply((block1,pw.GridEntity.getByName("dom-1")))
sym_bc.apply((block1,pw.GridEntity.getByName("dom-3")))
sym_bc.apply((block1,pw.GridEntity.getByName("dom-6")))

print("setting volume condition")
fluid_vc = pw.VolumeCondition.create()
fluid_vc.setName("solid")
fluid_vc.setPhysicalType("Solid")
fluid_vc.apply(block1)

# #====================================================================
# # Export ANSYS Fluent Case File
# #====================================================================
cas_path = r"C:\Users\zduro\cfd_locl\run_seeds\conjugate_heat_transfer\solid.cas"
pw_path = r"C:\Users\zduro\cfd_locl\run_seeds\conjugate_heat_transfer\solid_3d.pw"

print("Exporting CAS file")
with pw.Application.begin("CaeExport") as export_mode:
    export_mode.addAllEntities()
    export_mode.initialize(cas_path,strict=True, type="CAE")
    export_mode.verify()
    export_mode.write()

print("Saving PW file")
pw.Application.save(pw_path)

glf.close()