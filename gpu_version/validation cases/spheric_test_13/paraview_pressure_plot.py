"""Create a ParaView state and screenshot for SPHERIC Test 13 (perforated breakwater).

Top panel: animated 2D particle view zoomed on the perforated caisson chamber
(colored by Pressure). Bottom panels: spatial dynamic pressure distributions
Delta P(z) on the Front Face, Front Inner Wall, and Rear Inner Wall comparing
SPHExampleGPU, Experimental (Chen et al., 2007), and SPHERIC SPH reference
(Aristodemo et al., 2015).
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


WALLS = (
    ("front_face", "Front face"),
    ("front_inner", "Front inner wall"),
    ("rear_inner", "Rear inner wall"),
)


def make_pressure_plot(args):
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
        # Focus the camera on the perforated breakwater chamber like SPHERIC Fig. 2.
        particle_view.InteractionMode = "2D"
        particle_view.CameraPosition = [args.x_center - 0.10, args.z_center, 2.0]
        particle_view.CameraFocalPoint = [args.x_center - 0.10, args.z_center, 0.0]
        particle_view.CameraViewUp = [0.0, 1.0, 0.0]
        particle_view.CameraParallelScale = 0.36
        chart_root = layout.SplitViewVertical(particle_view, 0.52)
    else:
        layout = CreateLayout(name=f"SPHERIC Test 13 ({args.tag})")
        chart_root = 0

    charts = []
    previous_chart = None
    for idx in range(len(WALLS)):
        chart = CreateView("XYChartView")
        if idx == 0:
            AssignViewToLayout(view=chart, layout=layout, hint=chart_root)
        else:
            frac = 0.3333 if idx == 1 else 0.5
            hint = layout.SplitViewHorizontal(previous_chart, frac)
            AssignViewToLayout(view=chart, layout=layout, hint=hint)
        previous_chart = chart
        charts.append(chart)

    for (slug, title), chart in zip(WALLS, charts):

        chart.ChartTitle = f"{title} ({args.tag})"
        chart.BottomAxisTitle = "Dynamic pressure ΔP (kPa)"
        chart.LeftAxisTitle = "Elevation z (m)"
        chart.LeftAxisUseCustomRange = 1
        chart.LeftAxisRangeMinimum = 0.0 if slug == "front_face" else 0.18
        chart.LeftAxisRangeMaximum = float(args.z_max)
        chart.ShowBottomAxisGrid = 1
        chart.ShowLeftAxisGrid = 1
        chart.ShowLegend = 1

        def add_curve(filename, label, color, line_style, marker_style=0, thickness=2):
            csv_path = results / filename
            if not csv_path.is_file():
                return
            reader = CSVReader(registrationName=f"{slug}_{label}", FileName=[str(csv_path.resolve())])
            reader.UpdatePipeline()
            disp = Show(reader, chart, "XYChartRepresentation")
            # Render once so ParaView initializes the table column domain before locking series properties.
            disp.UseIndexForXAxis = 0
            disp.XArrayName = "delta_p_kpa"
            Render(chart)
            disp.SeriesVisibility = ["z_m"]
            disp.SeriesLabel = ["z_m", label]
            disp.SeriesColor = ["z_m", *(str(c) for c in color)]
            disp.SeriesLineStyle = ["z_m", str(line_style)]
            disp.SeriesLineThickness = ["z_m", str(thickness)]
            if marker_style:
                disp.SeriesMarkerStyle = ["z_m", str(marker_style)]
                disp.SeriesMarkerSize = ["z_m", "9"]
            else:
                disp.SeriesMarkerStyle = ["z_m", "0"]
            Render(chart)

        add_curve(f"{slug}_sim.csv", "SPHExampleGPU", (0.12, 0.47, 0.71), 1, thickness=2)
        add_curve(f"{slug}_sph_ref.csv", "SPHERIC SPH ref", (0.17, 0.63, 0.17), 2, thickness=2)
        add_curve(f"{slug}_exp.csv", "Exp. (Chen et al., 2007)", (0.10, 0.10, 0.10), 0, marker_style=4, thickness=2)

    is_headless = "pvpython" in Path(sys.executable).name.lower()
    if is_headless:
        layout.SetSize(1800, 1150)
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    t_peak = getattr(args, "t_peak", None)
    if t_peak is not None:
        scene.AnimationTime = float(t_peak)
    if sim_state.is_file():
        SetActiveView(particle_view)
    RenderAllViews()

    state_path = output / f"BreakwaterComparison_{args.tag}.pvsm"
    png_path = output / f"BreakwaterComparison_{args.tag}.png"
    SaveState(str(state_path.resolve()))
    if is_headless:
        SaveScreenshot(str(png_path.resolve()), layout, ImageResolution=[1800, 1150])
    else:
        SaveScreenshot(str(png_path.resolve()), layout)
    print(f"Saved ParaView state: {state_path}")
    print(f"Saved ParaView screenshot: {png_path}")
