"""Create a ParaView state and screenshot for SPHERIC Test 12 (floating box in waves).

Top panel: animated 2D flume zoomed around the floating box (colored by velocity).
Bottom panels: four side-by-side experimental comparisons against Hadzic et al. (2005):
  1. Wave elevation at Probe N1 (x = 1.16 m)
  2. Box Heave (m)
  3. Box Sway (m)
  4. Box Roll (deg)
"""
import runpy
import sys
from pathlib import Path

from paraview.simple import (
    AssignViewToLayout,
    CSVReader,
    CreateLayout,
    CreateView,
    GetAnimationScene,
    GetLayout,
    GetViews,
    Render,
    RenderAllViews,
    SaveScreenshot,
    SaveState,
    SetActiveView,
    Show,
)


CHARTS = (
    ("probe_n1", "Wave gauge Probe N1 (x = 1.16 m)", "Elevation (m)", (3.0, 10.0)),
    ("heave", "Floating box heave", "Heave (m)", (6.2, 8.2)),
    ("sway", "Floating box sway", "Sway (m)", (6.2, 8.2)),
    ("roll", "Floating box roll", "Roll (deg)", (6.2, 8.2)),
)


def make_floating_waves_plot(args):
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
        particle_view.CameraPosition = [2.15, 0.28, 2.5]
        particle_view.CameraFocalPoint = [2.15, 0.28, 0.0]
        particle_view.CameraViewUp = [0.0, 1.0, 0.0]
        particle_view.CameraParallelScale = 0.34
        chart_root = layout.SplitViewVertical(particle_view, 0.50)
    else:
        layout = CreateLayout(name="SPHERIC Test 12")
        chart_root = 0

    charts = []
    prev_chart = None
    for idx in range(len(CHARTS)):
        chart = CreateView("XYChartView")
        if idx == 0:
            AssignViewToLayout(view=chart, layout=layout, hint=chart_root)
        else:
            frac = 1.0 / (len(CHARTS) - idx + 1)
            hint = layout.SplitViewHorizontal(prev_chart, frac)
            AssignViewToLayout(view=chart, layout=layout, hint=hint)
        prev_chart = chart
        charts.append(chart)

    for (slug, title, ylabel, xrng), chart in zip(CHARTS, charts):

        chart.ChartTitle = title
        chart.BottomAxisTitle = "Time (s)"
        chart.LeftAxisTitle = ylabel
        chart.BottomAxisUseCustomRange = 1
        chart.BottomAxisRangeMinimum = xrng[0]
        chart.BottomAxisRangeMaximum = xrng[1]
        chart.ShowBottomAxisGrid = 1
        chart.ShowLeftAxisGrid = 1
        chart.ShowLegend = 1

        for suffix, label, color, lstyle, mstyle in (
            ("sim", "SPHExampleGPU", (0.12, 0.47, 0.71), "1", "0"),
            ("exp", "Exp. (Hadzic 2005)", (0.10, 0.10, 0.10), "2", "0"),
        ):
            csv_path = results / f"{slug}_{suffix}.csv"
            if not csv_path.is_file():
                continue
            reader = CSVReader(registrationName=f"{slug}_{suffix}", FileName=[str(csv_path.resolve())])
            reader.UpdatePipeline()
            disp = Show(reader, chart, "XYChartRepresentation")
            disp.UseIndexForXAxis = 0
            disp.XArrayName = "time_s"
            Render(chart)
            disp.SeriesVisibility = ["value"]
            disp.SeriesLabel = ["value", label]
            disp.SeriesColor = ["value", *(str(c) for c in color)]
            disp.SeriesLineStyle = ["value", lstyle]
            disp.SeriesLineThickness = ["value", "2"]
            disp.SeriesMarkerStyle = ["value", mstyle]
            Render(chart)

    is_headless = "pvpython" in Path(sys.executable).name.lower()
    if is_headless:
        layout.SetSize(1920, 1100)
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = float(args.t_snap)
    if sim_state.is_file():
        SetActiveView(particle_view)
    RenderAllViews()

    state_path = output / "FloatingWavesComparison.pvsm"
    png_path = output / "FloatingWavesComparison.png"
    SaveState(str(state_path.resolve()))
    if is_headless:
        SaveScreenshot(str(png_path.resolve()), layout, ImageResolution=[1920, 1100])
    else:
        SaveScreenshot(str(png_path.resolve()), layout)
    print(f"Saved ParaView state: {state_path}")
    print(f"Saved ParaView screenshot: {png_path}")
