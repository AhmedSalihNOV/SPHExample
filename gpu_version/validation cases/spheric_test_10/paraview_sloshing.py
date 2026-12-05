"""Create a ParaView state and screenshot for SPHERIC Test 10 (sloshing wave impact).

Top panel: animated 2D rolling tank colored by pressure, snapped at the peak impact frame.
Bottom panel: wall sensor pressure history comparing SPHExampleGPU against the
CEHINAV-UPM experimental trace, with a synchronized orange time playhead.
"""
import csv
import runpy
import sys
from pathlib import Path
from textwrap import dedent

from paraview.simple import (
    AssignViewToLayout,
    CSVReader,
    CreateLayout,
    CreateView,
    GetAnimationScene,
    GetLayout,
    GetViews,
    ProgrammableSource,
    Render,
    RenderAllViews,
    SaveScreenshot,
    SaveState,
    SetActiveView,
    Show,
)


def make_sloshing_plot(args):
    results = Path(args.results)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    sim_state = Path(args.simulation_state)
    if sim_state.is_file():
        runpy.run_path(str(sim_state.resolve()))
        render_views = [v for v in GetViews() if v.GetXMLName() == "RenderView"]
        if len(render_views) != 1:
            raise ValueError("Expected exactly one RenderView in the simulation state")
        particle_view = render_views[0]
        layout = GetLayout(particle_view)
        particle_view.InteractionMode = "2D"
        particle_view.CameraPosition = [0.0, 0.25, 2.5]
        particle_view.CameraFocalPoint = [0.0, 0.25, 0.0]
        particle_view.CameraViewUp = [0.0, 1.0, 0.0]
        particle_view.CameraParallelScale = 0.36
        chart_root = layout.SplitViewVertical(particle_view, 0.52)
    else:
        layout = CreateLayout(name=f"SPHERIC Test 10 ({args.case_name})")
        chart_root = 0

    chart = CreateView("XYChartView")
    AssignViewToLayout(view=chart, layout=layout, hint=chart_root)
    chart.ChartTitle = f"SPHERIC Test 10 ({args.case_name}) — {args.sensor} pressure"
    chart.BottomAxisTitle = "Time (s)"
    chart.LeftAxisTitle = "Pressure (Pa)"
    chart.ShowBottomAxisGrid = 1
    chart.ShowLeftAxisGrid = 1
    chart.ShowLegend = 1

    sim_rows = []
    with (results / "pressure_sim.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            sim_rows.append((float(row["time_s"]), float(row["pressure_pa"])))
    exp_rows = []
    with (results / "pressure_exp.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            exp_rows.append((float(row["time_s"]), float(row["pressure_pa"])))

    for fname, label, color, lstyle in (
        ("pressure_sim.csv", "SPHExampleGPU", (0.12, 0.47, 0.71), "1"),
        ("pressure_exp.csv", "Exp. (CEHINAV-UPM)", (0.10, 0.10, 0.10), "2"),
    ):
        reader = CSVReader(registrationName=f"sloshing_{label}", FileName=[str((results / fname).resolve())])
        reader.UpdatePipeline()
        disp = Show(reader, chart, "XYChartRepresentation")
        disp.UseIndexForXAxis = 0
        disp.XArrayName = "time_s"
        Render(chart)
        disp.SeriesVisibility = ["pressure_pa"]
        disp.SeriesLabel = ["pressure_pa", label]
        disp.SeriesColor = ["pressure_pa", *(str(c) for c in color)]
        disp.SeriesLineStyle = ["pressure_pa", lstyle]
        disp.SeriesLineThickness = ["pressure_pa", "2"]
        Render(chart)

    # Synchronized vertical time playhead
    times = [r[0] for r in sim_rows]
    p_all = [r[1] for r in sim_rows] + [r[1] for r in exp_rows]
    lo, hi = min(p_all), max(p_all)
    playhead = ProgrammableSource(registrationName="Current time")
    playhead.OutputDataSetType = "vtkTable"
    playhead.ScriptRequestInformation = dedent(f"""\
        from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as pipeline
        times = {times!r}
        info = self.GetExecutive().GetOutputInformation(0)
        info.Set(pipeline.TIME_STEPS(), times, len(times))
        info.Set(pipeline.TIME_RANGE(), (times[0], times[-1]), 2)
        """)
    playhead.Script = dedent(f"""\
        from vtkmodules.vtkCommonCore import vtkDoubleArray
        from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as pipeline
        info = self.GetExecutive().GetOutputInformation(0)
        t = info.Get(pipeline.UPDATE_TIME_STEP()) if info.Has(pipeline.UPDATE_TIME_STEP()) else {times[0]!r}
        tbl = self.GetOutputDataObject(0)
        tbl.Initialize()
        for name, vals in (("time_s", (t, t)), ("playhead", ({lo!r}, {hi!r}))):
            arr = vtkDoubleArray()
            arr.SetName(name)
            for v in vals:
                arr.InsertNextValue(v)
            tbl.AddColumn(arr)
        """)
    playhead.UpdatePipeline(float(args.t_peak))
    disp_p = Show(playhead, chart, "XYChartRepresentation")
    disp_p.UseIndexForXAxis = 0
    disp_p.XArrayName = "time_s"
    Render(chart)
    disp_p.SeriesVisibility = ["playhead"]
    disp_p.SeriesLabel = ["playhead", "Current time"]
    disp_p.SeriesColor = ["playhead", "0.95", "0.45", "0.05"]
    disp_p.SeriesLineStyle = ["playhead", "2"]
    disp_p.SeriesLineThickness = ["playhead", "2"]
    Render(chart)

    is_headless = "pvpython" in Path(sys.executable).name.lower()
    if is_headless:
        layout.SetSize(1600, 1100)
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = float(args.t_peak)
    if sim_state.is_file():
        SetActiveView(particle_view)
    RenderAllViews()

    state_path = output / f"SloshingComparison_{args.case_name}.pvsm"
    png_path = output / f"SloshingComparison_{args.case_name}.png"
    SaveState(str(state_path.resolve()))
    if is_headless:
        SaveScreenshot(str(png_path.resolve()), layout, ImageResolution=[1600, 1100])
    else:
        SaveScreenshot(str(png_path.resolve()), layout)
    print(f"Saved ParaView state: {state_path}")
    print(f"Saved ParaView screenshot: {png_path}")
