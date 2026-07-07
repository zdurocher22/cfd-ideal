import tecplot as tp
from tecplot.exception import *
from tecplot.constant import *

# Uncomment the following line to connect to a running instance of Tecplot 360:
# tp.session.connect()

tp.macro.execute_command("""$!ReadDataSet  '\"C:\\Users\\zduro\\cfd_locl\\cases\\first_test_inviscid_c4\\fvs.dat\" '
  ReadDataOption = New
  ResetStyle = No
  VarLoadMode = ByName
  AssignStrandIDs = Yes
  VarNameList = '\"x\" \"y\" \"z\" \"rho\" \"u\" \"v\" \"w\" \"vmag\" \"t\" \"p\" \"m\"'""")

tp.active_frame().plot().contour(0).variable_index=3
tp.active_frame().plot().fieldmaps(0).surfaces.surfaces_to_plot=SurfacesToPlot.ExposedCellFaces
tp.active_frame().plot().show_contour=True

# xmin = 

tp.macro.execute_extended_command(command_processor_id='Extract Precise Line',
    command="XSTART = -0.04 YSTART = 0 ZSTART = 0 XEND = 0 YEND = 0 ZEND = 0 NUMPTS = 50 EXTRACTTHROUGHVOLUME = F EXTRACTTOFILE = T EXTRACTFILENAME = 'C:\\Users\\zduro\\cfd_locl\\cases\\first_test_inviscid_c4\\line.dat' ")
# End Macro.

