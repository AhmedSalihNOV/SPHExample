"""Create a ParaView state and screenshot for SPHERIC Test 02 (3D dam break on a box obstacle).

Top panel: animated 3D fluid + obstacle view colored by velocity, snapped near initial box impact.
Bottom panels: 4-chart validation grid (H4 reservoir height, H2 pre-box height, P1 front-lower
impact pressure, and P3 front-upper impact pressure) comparing SPHExampleGPU against the
official MARIN experiment (Kleefsman et al., 2005).
"""
import runpy
import sys
from pathlib import Path

import paraview.simple as pvs
from paraview.simple import (
    AssignViewToLayout,
    CSVReader,
    Clip,
    CreateLayout,
    CreateView,
    GetActiveSource,
    GetAnimationScene,
    GetLayout,
    GetViews,
    Hide,
    Render,
    RenderAllViews,
    SaveScreenshot,
    SaveState,
    SetActiveSource,
    SetActiveView,
    Show,
)


CHARTS = (
    ("H4_m", "Reservoir height H4 (x = 0.582 m)", "Height (m)", (0.0, 0.62)),
    ("H2_m", "Tank height H2 (x = 2.228 m)", "Height (m)", (0.0, 0.42)),
    ("P1_pa", "Front-lower pressure P1 (z = 21 mm)", "Pressure (Pa)", (-1000.0, 14000.0)),
    ("P3_pa", "Front-upper pressure P3 (z = 101 mm)", "Pressure (Pa)", (-1000.0, 10000.0)),
)


def make_dambreak3d_plot(args):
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
        # Cut away the front glass wall (y < 0.01) so the 3D green-water impact on the box is clearly visible.
        src = GetActiveSource()
        if src is not None:
            Hide(src, particle_view)
            cut = Clip(registrationName="Cutaway (y > 0.01)", Input=src)
            cut.ClipType = "Plane"
            cut.ClipType.Origin = [1.61, 0.01, 0.50]
            cut.ClipType.Normal = [0.0, 1.0, 0.0]
            cut.Invert = 0
            disp = Show(cut, particle_view)
            disp.Representation = "Point Gaussian"
            disp.ColorArrayName = ["POINTS", "Velocity"]
            hide_widgets = getattr(pvs, "HideInteractiveWidgets", getattr(pvs, "Hide3DWidgets", None))
            if hide_widgets is not None:
                hide_widgets(proxy=cut.ClipType)
            SetActiveSource(src)
        particle_view.CameraPosition = [1.85, -2.55, 1.35]
        particle_view.CameraFocalPoint = [1.75, 0.50, 0.28]
        particle_view.CameraViewUp = [0.0, 0.0, 1.0]
        chart_root = layout.SplitViewVertical(particle_view, 0.50)
    else:
        layout = CreateLayout(name="SPHERIC Test 02 (3D Dam Break)")
        chart_root = 0

    left_top = CreateView("XYChartView")
    AssignViewToLayout(view=left_top, layout=layout, hint=chart_root)
    right_top_hint = layout.SplitViewHorizontal(left_top, 0.50)
    right_top = CreateView("XYChartView")
    AssignViewToLayout(view=right_top, layout=layout, hint=right_top_hint)

    left_bot_hint = layout.SplitViewVertical(left_top, 0.50)
    left_bot = CreateView("XYChartView")
    AssignViewToLayout(view=left_bot, layout=layout, hint=left_bot_hint)

    right_bot_hint = layout.SplitViewVertical(right_top, 0.50)
    right_bot = CreateView("XYChartView")
    AssignViewToLayout(view=right_bot, layout=layout, hint=right_bot_hint)

    views = (left_top, right_top, left_bot, right_bot)
    for (col, title, ylabel, yrange), chart in zip(CHARTS, views):
        chart.ChartTitle = title
        chart.BottomAxisTitle = "Time (s)"
        chart.LeftAxisTitle = ylabel
        chart.LeftAxisUseCustomRange = 1
        chart.LeftAxisRangeMinimum = yrange[0]
        chart.LeftAxisRangeMaximum = yrange[1]
        chart.ShowBottomAxisGrid = 1
        chart.ShowLeftAxisGrid = 1
        chart.ShowLegend = 1

        for fname, label, color, lstyle in (
            ("marin_sim.csv", "SPHExampleGPU", (0.12, 0.47, 0.71), "1"),
            ("marin_exp.csv", "Exp. (MARIN / Kleefsman 2005)", (0.10, 0.10, 0.10), "2"),
        ):
            csv_path = results / fname
            if not csv_path.is_file():
                continue
            reader = CSVReader(registrationName=f"{col}_{label}", FileName=[str(csv_path.resolve())])
            reader.UpdatePipeline()
            disp = Show(reader, chart, "XYChartRepresentation")
            disp.UseIndexForXAxis = 0
            disp.XArrayName = "time_s"
            Render(chart)
            disp.SeriesVisibility = [col]
            disp.SeriesLabel = [col, label]
            disp.SeriesColor = [col, *(str(c) for c in color)]
            disp.SeriesLineStyle = [col, lstyle]
            disp.SeriesLineThickness = [col, "2"]
            Render(chart)

    is_headless = "pvpython" in Path(sys.executable).name.lower()
    if is_headless:
        layout.SetSize(1800, 1200)
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = float(getattr(args, "t_impact", 0.45))
    if sim_state.is_file():
        SetActiveView(particle_view)
    RenderAllViews()

    state_path = output / "DamBreak3DComparison.pvsm"
    png_path = output / "DamBreak3DComparison.png"
    SaveState(str(state_path.resolve()))
    if is_headless:
        SaveScreenshot(str(png_path.resolve()), layout, ImageResolution=[1800, 1200])
    else:
        SaveScreenshot(str(png_path.resolve()), layout)
    print(f"Saved ParaView state: {state_path}")
    print(f"Saved ParaView screenshot: {png_path}")
