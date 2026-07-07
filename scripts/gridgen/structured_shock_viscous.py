from pointwise import GlyphClient
from pointwise.glyphapi import *
from pathlib import Path
import csv



#====================================================================
# POINTWISE setup
#====================================================================
# Note: this will consume a Pointwise license
def echo(line):
    print("Script: {0}".format(line), end='')  # Not Python 2.7 compatible

# Run
glf = GlyphClient(callback=echo)
glf.connect()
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

# Shock scaling (scaling values for the shock-based outer boundary)
SHOCK_SCALE_X = 1.01
SHOCK_SCALE_Y = 1.2
SHOCK_SCALE_Z = 1

# Spline generation settings
CSV_FILE = "shock_curve_2d.csv"  # Path to shock location CSV
OUTPUT_FILE = "shock_curve_2d.pw"  # Output Pointwise file
POINTS = 999  # Use this many points from the CSV data

# handle missing shock data file
csv_path = Path(CSV_FILE)
if not csv_path.exists():
    print(f"ERROR: {CSV_FILE} not found!")
    exit(1)

# read csv shock data
points = []
with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader):
        try:
            x = float(row['x'])
            y = float(row['y'])
            z = float(row.get('z', 0.0))  # Default z=0 if not in CSV
            points.append((x, y, z))
        except (ValueError, KeyError) as e:
            print(f"WARNING: Could not parse row {i}: {e}")
            continue

# handle empty csv
if len(points) == 0:
    print("ERROR: No valid points in CSV!")
    exit(1)
print(f"Loaded {len(points)} points from CSV")

# read csv shock data
points = []
with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader):
        try:
            x = float(row['x'])
            y = float(row['y'])
            z = float(row.get('z', 0.0))  # Default z=0 if not in CSV
            points.append((x, y, z))
        except (ValueError, KeyError) as e:
            print(f"WARNING: Could not parse row {i}: {e}")
            continue

# handle empty csv
if len(points) == 0:
    print("ERROR: No valid points in CSV!")
    exit(1)
print(f"Loaded {len(points)} points from CSV")

# ===== NEW: Trim shock data beyond RAMC_L =====
original_count = len(points)
points = [pt for pt in points if pt[0] <= RAMC_L]
trimmed_count = original_count - len(points)

if trimmed_count > 0:
    print(f"Trimmed {trimmed_count} points with x > {RAMC_L} m")
    print(f"Remaining points: {len(points)}")

if len(points) == 0:
    print("ERROR: No points remain after trimming to x ≤ RAMC_L!")
    exit(1)

# select points from csv to use in spline
# handle edge cases
if POINTS > len(points):
    print(f"WARNING: Requested {POINTS} points but only {len(points)} available.")
    print(f"         Using all {len(points)} points instead.")
    selected_points = points
# ... rest of the point selection code continues ...

# select points from csv to use in spline
# handle edge cases
if POINTS > len(points):
    print(f"WARNING: Requested {POINTS} points but only {len(points)} available.")
    print(f"         Using all {len(points)} points instead.")
    selected_points = points
elif POINTS <= 1:
    print("ERROR: POINTS must be greater than 1!")
    exit(1)
elif POINTS == 2:
    # Only first and last point
    selected_points = [points[0], points[-1]]
# uniform point selection algorithm
else:
    # Select POINTS total: first, last, and POINTS-2 evenly distributed interior points
    interior_indices = np.linspace(1, len(points) - 2, POINTS - 2, dtype=int)
    selected_indices = np.concatenate(([0], interior_indices, [len(points) - 1]))
    selected_indices = np.sort(np.unique(selected_indices))  # Ensure sorted and unique
    selected_points = [points[i] for i in selected_indices]

# error handling
if len(selected_points) < 2:
    print("ERROR: Not enough points to create spline (need at least 2)!")
    exit(1)

# Set the y value of the first point to zero
selected_points[0] = (selected_points[0][0], 0.0, selected_points[0][2])

# See RamC_mesh_plan.pptx for details on points
pt1 = (0,0,0)
pt2 = selected_points[0]
pt5 = selected_points[len(selected_points)-1]
pt6 = (RAMC_L, RAMC_R*math.cos(RAMC_ANGLE)+math.tan(RAMC_ANGLE)*(RAMC_L-RAMC_R*(1-math.sin(RAMC_ANGLE))), 0)
pt7 = (RAMC_L, 0, 0)
pt8 = (RAMC_R, 0, 0)

# note that scaling occurs from the bottom right corner, not the origin
pt4 = (pt5[0], pt5[1]*SHOCK_SCALE_Y, pt5[2])
pt3 = ((pt2[0]-RAMC_L)*SHOCK_SCALE_X + RAMC_L, pt2[1], pt2[2])

print(f"\n {pt1}\n {pt2}\n {pt3}\n {pt4}\n {pt5}\n {pt6}\n {pt7}\n {pt8}\n")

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
    #====make the centerline (straight line from nose to base)=====
    centerline_seg = pw.SegmentSpline()
    # add the points
    centerline_seg.addPoint(pt1)
    centerline_seg.addPoint(pt7)
    # finish up creating the connector
    centerline_con = pw.Connector()
    centerline_con.addSegment(centerline_seg)
    centerline_con.calculateDimension()

    #====make the blunt nose (arc from center)======================
    bluntnose_seg = pw.SegmentCircle()
    # add the points
    bluntnose_seg.addPoint(pt1)
    bluntnose_seg.addPoint(pt8)
    bluntnose_seg.setEndAngle(81)
    bluntnose_seg.flipArc()
    # finish up creating the connector
    bluntnose_con = pw.Connector()
    bluntnose_con.addSegment(bluntnose_seg)
    bluntnose_con.calculateDimension()
    # get the position of the edge of our new arc
    pt9 = bluntnose_seg.getPosition(1,arc=True)

    #====make the cone line (from blunt nose to base)===============
    cone_seg = pw.SegmentSpline()
    # add the points
    cone_seg.addPoint(pt9)
    cone_seg.addPoint(pt6)
    # finish up creating the connector
    cone_con = pw.Connector()
    cone_con.addSegment(cone_seg)
    cone_con.calculateDimension()

    #====make the base line (from center of base to edge)===========
    base_seg = pw.SegmentSpline()
    # add the points
    base_seg.addPoint(pt6)
    base_seg.addPoint(pt7)
    # finish up creating the connector
    base_con = pw.Connector()
    base_con.addSegment(base_seg)
    base_con.calculateDimension()

# join arc and cone line
pw.Connector.join((bluntnose_con,cone_con))

pw.Display.resetView("-Z")


#====================================================================
# Build SHOCK Spline
#====================================================================
print("\nBuilding SHOCK Spline")
print(f"Using {len(selected_points)} points from {len(points)} total:")
print(f"  first point: {selected_points[0]}")
print(f"  last point:  {selected_points[-1]}")
# set creator [pw::Application begin Create]
with pw.Application.begin("Create") as creator:
    # set seg [pw::SegmentSpline create]
    shock_seg = pw.SegmentSpline()
    
    # add the points
    for pt in selected_points:
        shock_seg.addPoint(pt)
        #print(f"  Added point: {pt}")

    # finish up creating the connector
    shock_con = pw.Connector()
    shock_con.addSegment(shock_seg)
    shock_con.calculateDimension()

    # "$creator end" is implied

#====make a copy of of the shock spline ============================
print("\nCopying SHOCK Spline")
pw.Application.setClipboard(shock_con)
with pw.Application.begin("Paste") as paste_mode:
    outer_con = paste_mode.getEntities()[0]
    with pw.Application.begin("Modify", outer_con) as modify_mode:
        # Scale with anchor point (1.2954, 0, 0) and scale factors (1.01, 1.2, 1.2)
        transform = Transform.scaling([SHOCK_SCALE_X, SHOCK_SCALE_Y, SHOCK_SCALE_Z], anchor=pt7)
        pw.Entity.transform(transform, modify_mode.getEntities())


# #====scale the shock spline to push it outwards ====================
# with pw.Application.begin("Modify", outer_con) as modify_mode:
#     # Scale with anchor point (1.2954, 0, 0) and scale factors (1.01, 1.2, 1.2)
#     transform = Transform.scaling([sh_scale_x, sh_scale_y, sh_scale_z], anchor=pt7)
#     pw.Entity.transform(transform, modify_mode.getEntities())


#====================================================================
# Build symmetry boundary and outflow boundary
#====================================================================
pw.Connector.setDefault("Dimension", 10)

with pw.Application.begin("Create") as creator:

    #====make symmetry boundary (straight line from nose forward)====
    print("\nBuilding Symmetry Boundary Splines")
    sym_seg_inner = pw.SegmentSpline()
    # add the points
    sym_seg_inner.addPoint(pt1)
    sym_seg_inner.addPoint(pt2)
    # finish up creating the connector
    sym_con_inner = pw.Connector()
    sym_con_inner.addSegment(sym_seg_inner)
    sym_con_inner.calculateDimension()

    sym_seg_outer = pw.SegmentSpline()
    # add the points
    sym_seg_outer.addPoint(pt2)
    sym_seg_outer.addPoint(pt3)
    # finish up creating the connector
    sym_con_outer = pw.Connector()
    sym_con_outer.addSegment(sym_seg_outer)
    sym_con_outer.calculateDimension()
    
    #====make the outflow boundary ==================================
    print("\nBuilding Outflow Boundary Splines")
    out_seg_inner = pw.SegmentSpline()
    # add the points
    out_seg_inner.addPoint(pt6)
    out_seg_inner.addPoint(pt5)
    # finish up creating the connector
    out_con_inner = pw.Connector()
    out_con_inner.addSegment(out_seg_inner)
    out_con_inner.calculateDimension()

    out_seg_outer = pw.SegmentSpline()
    # add the points
    out_seg_outer.addPoint(pt5)
    out_seg_outer.addPoint(pt4)
    # finish up creating the connector
    out_con_outer = pw.Connector()
    out_con_outer.addSegment(out_seg_outer)
    out_con_outer.calculateDimension()

pw.Display.resetView("-Z")


#====================================================================
# Set connector point Dimension and Spacing
#====================================================================
LENGTHWISE_DIM = 40
INNER_DIM = 20
OUTER_DIM = 10

print("\nAdjusting Points on Connectors")
#====Dimensions======================================================
bluntnose_con.setDimension(LENGTHWISE_DIM)
shock_con.setDimension(LENGTHWISE_DIM)
outer_con.setDimension(LENGTHWISE_DIM)
sym_con_inner.setDimension(INNER_DIM)
out_con_inner.setDimension(INNER_DIM)
sym_con_outer.setDimension(OUTER_DIM)
out_con_outer.setDimension(OUTER_DIM)
#====Spacing=========================================================
MIN_WALL = 0.0001  # minimum spacing at wall
MIN_SHOCK = 0.0001 # minimum spacing at shock
MIN_NOSE = 0.001   # minimum spacing at nose
SHOCK_NOSE_SCALE = (abs(pt2[0])+RAMC_R)/(abs(pt1[0])+RAMC_R)  # scale flowwise spacing on shock connector
# OUTER_NOSE_SCALE = math.sqrt(SHOCK_SCALE_X*SHOCK_SCALE_Y)*SHOCK_NOSE_SCALE  # "" outer connector
OUTER_NOSE_SCALE = (abs(pt3[0])+RAMC_R)/(abs(pt1[0])+RAMC_R)*1.3   # "" outer connector

print(SHOCK_NOSE_SCALE)
print(OUTER_NOSE_SCALE)

# set uniform lengthwise distributions to start out
with pw.Application.begin("Modify", bluntnose_con) as modify_mode:
    bluntnose_con.replaceDistribution(1,pw.DistributionTanh())
with pw.Application.begin("Modify", shock_con) as modify_mode:
    shock_con.replaceDistribution(1,pw.DistributionTanh())
with pw.Application.begin("Modify", outer_con) as modify_mode:
    outer_con.replaceDistribution(1,pw.DistributionTanh())

# increase lengthwise point density near nose
with pw.Application.begin("Modify", bluntnose_con) as modify_mode:
    bluntnose_dist = bluntnose_con.getDistribution(1)
    bluntnose_dist.setBeginSpacing(MIN_NOSE)
with pw.Application.begin("Modify", shock_con) as modify_mode:
    shock_dist = shock_con.getDistribution(1)
    shock_dist.setBeginSpacing(MIN_NOSE*SHOCK_NOSE_SCALE)
with pw.Application.begin("Modify", outer_con) as modify_mode:
    shock_dist = outer_con.getDistribution(1)
    shock_dist.setBeginSpacing(MIN_NOSE*OUTER_NOSE_SCALE)

  # increase point density on sym and outflow near shock
with pw.Application.begin("Modify", sym_con_inner) as modify_mode:
    sym_inner_dist = sym_con_inner.getDistribution(1)
    sym_inner_dist.setEndSpacing(MIN_SHOCK)
with pw.Application.begin("Modify", outer_con) as modify_mode:
    sym_outer_dist = sym_con_outer.getDistribution(1)
    sym_outer_dist.setBeginSpacing(MIN_SHOCK)  

  # increase point density on sym and outflow near shock
with pw.Application.begin("Modify", out_con_inner) as modify_mode:
    out_inner_dist = out_con_inner.getDistribution(1)
    out_inner_dist.setEndSpacing(MIN_SHOCK)
with pw.Application.begin("Modify", out_con_outer) as modify_mode:
    out_outer_dist = out_con_outer.getDistribution(1)
    out_outer_dist.setBeginSpacing(MIN_SHOCK)  

  # increase point density near wall
with pw.Application.begin("Modify", out_con_inner) as modify_mode:
    out_inner_dist = out_con_inner.getDistribution(1)
    out_inner_dist.setBeginSpacing(MIN_WALL)
with pw.Application.begin("Modify", out_con_outer) as modify_mode:
    sym_inner_dist = sym_con_inner.getDistribution(1)
    sym_inner_dist.setBeginSpacing(MIN_WALL)  

#====================================================================
# Make DOMAINs
#====================================================================
print("\nBuilding inner DOMAIN")
pw.Application.setGridPreference("Structured")
with pw.Application.begin("Create") as creator:
    edge1 = pw.Edge()
    edge1.addConnector(bluntnose_con)
    edge2 = pw.Edge()
    edge2.addConnector(sym_con_inner)
    edge3 = pw.Edge()
    edge3.addConnector(shock_con)
    edge4 = pw.Edge()
    edge4.addConnector(out_con_inner)
    domain1 = pw.DomainStructured()
    domain1.addEdge(edge1)
    domain1.addEdge(edge2)
    domain1.addEdge(edge3)
    domain1.addEdge(edge4)

pw.Display.resetView("-Z")

print("\nBuilding outer DOMAIN")
with pw.Application.begin("Create") as creator:
    edge1 = pw.Edge()
    edge1.addConnector(shock_con)
    edge2 = pw.Edge()
    edge2.addConnector(sym_con_outer)
    edge3 = pw.Edge()
    edge3.addConnector(outer_con)
    edge4 = pw.Edge()
    edge4.addConnector(out_con_outer)
    domain2 = pw.DomainStructured()
    domain2.addEdge(edge1)
    domain2.addEdge(edge2)
    domain2.addEdge(edge3)
    domain2.addEdge(edge4)

#====================================================================
# Fix domain skewness
#====================================================================
# with pw.Application.begin("EllipticSolver", (domain1)) as elliptic_solver:
#     domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=1)
#     elliptic_solver.run(100)

# with pw.Application.begin("EllipticSolver", (domain1)) as solver:
#     domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Interpolate", edge=4)
#     domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=3)
#     domain1.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)
#     solver.run(100)

# with pw.Application.begin("EllipticSolver", (domain2)) as solver:
#     domain2.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=1)
#     domain2.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)
#     solver.run(100)  

# numbering for domain edges is:
# 1  wall
# 2  sym
# 3  inflow
# 4  outflow


with pw.Application.begin("EllipticSolver", (domain1)) as solver:
    domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=1)
    domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
    domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Interpolate", edge=3)
    domain1.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)

    domain1.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
    domain1.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
    domain1.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=3)
    domain1.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
    
    # allows points to slide to get to more optimal spacing
    domain1.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=1)
    domain1.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)

    solver.run(2*LENGTHWISE_DIM)


with pw.Application.begin("EllipticSolver", (domain1)) as solver:
    # fix points in place to allow edge angle blending to work
    domain1.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=3)
    domain1.setEllipticSolverAttribute("EdgeConstraint", "Fixed", edge=1)
    # apply orthogonal blending
    domain1.setEllipticSolverAttribute("EdgeAngleBlend", 20, edge=1)
    domain1.setEllipticSolverAttribute("EdgeAngleBlend", 20, edge=3)

    solver.run(500)

with pw.Application.begin("EllipticSolver", (domain2)) as solver:
    domain2.setEllipticSolverAttribute("EdgeSpacingCalculation", "Interpolate", edge=1)
    domain2.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=2)
    domain2.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=3)
    domain2.setEllipticSolverAttribute("EdgeSpacingCalculation", "Current", edge=4)

    domain2.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=1)
    domain2.setEllipticSolverAttribute("EdgeAngleCalculation", "Orthogonal", edge=2)
    domain2.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=3)
    domain2.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)

    domain2.setEllipticSolverAttribute("EdgeAngleBlend", 20, edge=1)
    domain2.setEllipticSolverAttribute("EdgeConstraint", "Orthogonal", edge=3)
    solver.run(500)  


#====================================================================
# Extract Grid Quality Metrics
#====================================================================
print(domain1.getQuadrangleCellCount()+domain2.getQuadrangleCellCount())


with pw.Examine("DomainSkewEquiangle") as exam:
    exam.addEntity((domain1,domain2))
    exam.examine()
    print("\nMax Skewness")
    print(exam.getMaximum())


with pw.Examine("DomainAreaRatio") as exam:
    exam.addEntity((domain1,domain2))
    exam.examine()
    print("\nMax Area Ratio")
    print(exam.getMaximum())

with pw.Examine("DomainAspectRatio") as exam:
    exam.addEntity((domain1,domain2))
    exam.examine()
    print("\nMax Aspect Ratio")
    print(exam.getMaximum())

# print(sym_con_inner.getAverageSpacing())

# with pw.Application.begin("EllipticSolver", [domain1]) as solver:
#     domain1.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
#     solver.setActiveSubGrids(domain1, [])
#     solver.run(entities=[domain1], mode="Initialize")
#     solver.run(100)

# with pw.Application.begin("EllipticSolver", [domain2]) as solver:
#     # Final edge setting (Interpolate, after Orthogonal attempt)
#     domain2.setEllipticSolverAttribute("EdgeAngleCalculation", "Interpolate", edge=4)
#     solver.setActiveSubGrids(domain2, [])
#     solver.run(entities=[domain2], mode="Initialize")
#     solver.run(100)
    
#     # Examine mesh quality
#     examiner = pw.Examine.create("DomainSkewEquiangle")
#     examiner.addEntity([domain2])
#     examiner.examine()
#     pw.CutPlane.applyMetric({})
#     examiner.delete()


# #====================================================================
# # 3D view
# #====================================================================
# print("Making it 3D")
# pw.Display.saveView( 1, ((0,0,0),(-0.4409684838488812, -0.4220298131317325, 2.2150250383878856e-16), (0.47239157315153324, 0.8616687474702704, 0.18540003033558364), 48.97643332383268, 2.372662360648117))
# pw.Display.setViewName(1,"3D")
# pw.Display.recallView(1)


# #====================================================================
# # Translate up, then rotate about x axis to create a 3D domain
# #====================================================================
# with pw.Application.begin("Modify", (domain1,domain2)) as modify_mode:
#     transform = Transform.translation([0,0.001,0])
#     pw.Entity.transform(transform, modify_mode.getEntities())

# with pw.Application.begin("Create") as creator:
#     face_unstructured = pw.FaceUnstructured.createFromDomains((domain1,domain2))
#     face1 = face_unstructured[0]
#     block1 = pw.BlockExtruded()
#     block1.addFace(face1)

# with pw.Application.begin("ExtrusionSolver", block1) as extrusion_mode:
#     block1.setExtrusionSolverAttribute("Mode","Rotate")
#     block1.setExtrusionSolverAttribute("RotateAxisStart",(1,0,0))
#     block1.setExtrusionSolverAttribute("RotateAxisEnd",(-1,0,0))
#     block1.setExtrusionSolverAttribute("RotateAngle",6)
#     extrusion_mode.run(1)


# #====================================================================
# # Set Volume and Boundary Conditions
# #====================================================================
# print("setting boundary conditions")
# wall_bc = pw.BoundaryCondition.create()
# wall_bc.setName("wall")
# wall_bc.setPhysicalType("Wall")
# wall_bc.apply((block1,pw.GridEntity.getByName("dom-3")))

# sym_bc = pw.BoundaryCondition.create()
# sym_bc.setName("sym")
# sym_bc.setPhysicalType("Symmetry")
# sym_bc.apply((block1,pw.GridEntity.getByName("dom-1")))
# sym_bc.apply((block1,pw.GridEntity.getByName("dom-2")))
# sym_bc.apply((block1,pw.GridEntity.getByName("dom-4")))
# sym_bc.apply((block1,pw.GridEntity.getByName("dom-5")))
# sym_bc.apply((block1,pw.GridEntity.getByName("dom-9")))
# sym_bc.apply((block1,pw.GridEntity.getByName("dom-10")))

# inflow_bc = pw.BoundaryCondition.create()
# inflow_bc.setName("inflow")
# inflow_bc.setPhysicalType("Velocity Inlet")
# inflow_bc.apply((block1,pw.GridEntity.getByName("dom-6")))

# outflow_bc = pw.BoundaryCondition.create()
# outflow_bc.setName("outflow")
# outflow_bc.setPhysicalType("Outflow")
# outflow_bc.apply((block1,pw.GridEntity.getByName("dom-7")))
# outflow_bc.apply((block1,pw.GridEntity.getByName("dom-8")))


# print("setting volume condition")
# fluid_vc = pw.VolumeCondition.create()
# fluid_vc.setName("fluid")
# fluid_vc.setPhysicalType("Fluid")
# fluid_vc.apply(block1)

# #====================================================================
# # Export ANSYS Fluent Case File
# #====================================================================
# cas_path = r"C:\Users\zduro\cfd_locl\scripts\gridgen\grid.cas"
# pw_path = r"C:\Users\zduro\cfd_locl\scripts\gridgen\grid.pw"
# print("Exporting CAS file")
# with pw.Application.begin("CaeExport") as export_mode:
#     export_mode.addAllEntities()
#     export_mode.initialize(cas_path,strict=True, type="CAE")
#     export_mode.verify()
#     export_mode.write()

# print("Saving PW file")
# pw.Application.save(pw_path)

# glf.close()
