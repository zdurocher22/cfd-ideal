import tecplot as tp
from tecplot.exception import *
from tecplot.constant import *

# Uncomment the following line to connect to a running instance of Tecplot 360:
# tp.session.connect()

tp.macro.execute_command("""$!ReadDataSet  '\"C:\\Users\\zduro\\cfd_locl\\cases\\manual_trajectory\\77km_coarse\\fvs.dat\" '
  ReadDataOption = New
  ResetStyle = No
  VarLoadMode = ByName
  AssignStrandIDs = Yes
  VarNameList = '\"x\" \"y\" \"z\" \"rho\" \"u\" \"v\" \"w\" \"vmag\" \"t\" \"p\" \"m\"'""")
tp.macro.execute_command('''$!Pick AddAtPosition
  X = 4.121979735
  Y = 3.59216679657
  CollectingObjectsMode = HomogeneousAdd
  ConsiderStyle = Yes''')
tp.active_frame().plot().rgb_coloring.red_variable_index=3
tp.active_frame().plot().rgb_coloring.green_variable_index=3
tp.active_frame().plot().rgb_coloring.blue_variable_index=3
tp.active_frame().plot().contour(0).variable_index=3
tp.active_frame().plot().contour(1).variable_index=7
tp.active_frame().plot().contour(2).variable_index=8
tp.active_frame().plot().contour(3).variable_index=9
tp.active_frame().plot().contour(4).variable_index=10
tp.active_frame().plot().contour(5).variable_index=3
tp.active_frame().plot().contour(6).variable_index=3
tp.active_frame().plot().contour(7).variable_index=3
tp.active_frame().plot().fieldmaps().contour.show=False
tp.active_frame().plot().fieldmaps(0).surfaces.surfaces_to_plot=SurfacesToPlot.ExposedCellFaces
tp.active_frame().plot().fieldmaps(0).contour.show=True
tp.active_frame().plot().show_contour=True
tp.macro.execute_command('$!RedrawAll')
tp.export.save_png('C:\\Users\\zduro\\cfd_locl\\cases\\manual_trajectory\\77km_coarse\\untitled.png',
    width=1443,
    region=ExportRegion.AllFrames,
    supersample=1,
    convert_to_256_colors=False)
tp.macro.execute_command('''$!Pick AddAtPosition
  X = 2.65042868277
  Y = 3.63581449727
  ConsiderStyle = Yes''')
# End Macro.

