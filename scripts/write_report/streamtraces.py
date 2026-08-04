import tecplot as tp
from tecplot.exception import *
from tecplot.constant import *

tp.macro.execute_command("""$!ReadDataSet  '\"C:\\Users\\zduro\\cfd_locl\\cases\\starting_ramc\\vibration2_refined2x_stagnation4x\\fvs.dat\" '
  ReadDataOption = New
  ResetStyle = No
  VarLoadMode = ByName
  AssignStrandIDs = Yes
  VarNameList = '\"x\" \"y\" \"z\" \"rho\" \"u\" \"v\" \"w\" \"vmag\" \"t\" \"p\" \"m\"'""")

tp.active_frame().plot().fieldmaps(0).surfaces.surfaces_to_plot=SurfacesToPlot.BoundaryFaces


tp.active_frame().plot(PlotType.Cartesian3D).vector.u_variable_index=4
tp.active_frame().plot(PlotType.Cartesian3D).vector.v_variable_index=5
tp.active_frame().plot(PlotType.Cartesian3D).vector.w_variable_index=6

tp.active_frame().plot().streamtraces.timing.reset_delta()
tp.active_frame().plot().streamtraces.rod_ribbon.width=0.00625103
tp.active_frame().plot().show_streamtraces=True

tp.active_frame().plot().streamtraces.add(seed_point=[1.28507, 0.584339, 0],stream_type=Streamtrace.SurfaceLine)
tp.active_frame().plot().streamtraces.add(seed_point=[1.28532, 0.501917, 0],stream_type=Streamtrace.SurfaceLine)
tp.active_frame().plot().streamtraces.add(seed_point=[1.28558, 0.419496, 0],stream_type=Streamtrace.SurfaceLine)
tp.active_frame().plot().streamtraces.add(seed_point=[1.28584, 0.337074, 0],stream_type=Streamtrace.SurfaceLine)

tp.macro.execute_command('$!RedrawAll')
tp.active_frame().plot().streamtraces.extract()
tp.data.save_tecplot_ascii('C:\\Users\\zduro\\Downloads\\STREAM_DATA.dat',
    zones=[1,2,3,4],
    include_text=False,
    precision=9,
    include_geom=False,
    include_data_share_linkage=True,
    use_point_format=True)