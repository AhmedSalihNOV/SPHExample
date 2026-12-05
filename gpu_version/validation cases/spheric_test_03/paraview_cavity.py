"""Create a ParaView state and screenshot for SPHERIC Test 03 (lid-driven cavity).

Top panel: animated 2D lid-driven square cavity colored by velocity magnitude.
Bottom left: steady-state vertical centerline u(0.5, y) vs Ghia et al. (1982).
Bottom center: steady-state horizontal centerline v(x, 0.5) vs Ghia et al. (1982).
Bottom right: kinetic energy history KE(t) showing convergence to steady state.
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


def make_cavity_plot(args):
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
        particle_view.CameraPosition = [0.5, 0.5, 2.5]
        particle_view.CameraFocalPoint = [0.5, 0.5, 0.0]
        particle_view.CameraViewUp = [0.0, 1.0, 0.0]
        particle_view.CameraParallelScale = 0.62
        chart_root = layout.SplitViewVertical(particle_view, 0.50)
    else:
        layout = CreateLayout(name=f"SPHERIC Test 03 (Re={args.reynolds})")
        chart_root = 0

    def add_csv_series(chart, filename, reg_name, x_col, y_col, label, color, lstyle, mstyle="0"):
        csv_path = results / filename
        if not csv_path.is_file():
            return
        reader = CSVReader(registrationName=reg_name, FileName=[str(csv_path.resolve())])
        reader.UpdatePipeline()
        disp = Show(reader, chart, "XYChartRepresentation")
        disp.UseIndexForXAxis = 0
        disp.XArrayName = x_col
        Render(chart)
        disp.SeriesVisibility = [y_col]
        disp.SeriesLabel = [y_col, label]
        disp.SeriesColor = [y_col, *(str(c) for c in color)]
        disp.SeriesLineStyle = [y_col, lstyle]
        disp.SeriesLineThickness = [y_col, "2"]
        disp.SeriesMarkerStyle = [y_col, mstyle]
        if mstyle != "0":
            disp.SeriesMarkerSize = [y_col, "8"]
        Render(chart)

    # Finalize ALL layout splits before adding any curves so Qt never resets SeriesVisibility.
    u_chart = CreateView("XYChartView")
    AssignViewToLayout(view=u_chart, layout=layout, hint=chart_root)
    v_hint = layout.SplitViewHorizontal(u_chart, 0.3333)
    v_chart = CreateView("XYChartView")
    AssignViewToLayout(view=v_chart, layout=layout, hint=v_hint)
    ke_hint = layout.SplitViewHorizontal(v_chart, 0.5)
    ke_chart = CreateView("XYChartView")
    AssignViewToLayout(view=ke_chart, layout=layout, hint=ke_hint)

    # 1. Vertical centerline u(0.5, y) vs y
    u_chart.ChartTitle = f"Re = {args.reynolds}: u(0.5, y) centerline"
    u_chart.BottomAxisTitle = "u / U_lid"
    u_chart.LeftAxisTitle = "y / L"
    u_chart.ShowBottomAxisGrid = 1
    u_chart.ShowLeftAxisGrid = 1
    u_chart.ShowLegend = 1
    add_csv_series(u_chart, "centerline_u_sim.csv", "u_sim", "u", "y", "SPHExampleGPU", (0.12, 0.47, 0.71), "1")
    add_csv_series(u_chart, "centerline_u_ghia.csv", "u_ghia", "u", "y", "Ghia et al. (1982)", (0.10, 0.10, 0.10), "0", "4")

    # 2. Horizontal centerline v(x, 0.5) vs x
    v_chart.ChartTitle = f"Re = {args.reynolds}: v(x, 0.5) centerline"
    v_chart.BottomAxisTitle = "x / L"
    v_chart.LeftAxisTitle = "v / U_lid"
    v_chart.ShowBottomAxisGrid = 1
    v_chart.ShowLeftAxisGrid = 1
    v_chart.ShowLegend = 1
    add_csv_series(v_chart, "centerline_v_sim.csv", "v_sim", "x", "v", "SPHExampleGPU", (0.12, 0.47, 0.71), "1")
    add_csv_series(v_chart, "centerline_v_ghia.csv", "v_ghia", "x", "v", "Ghia et al. (1982)", (0.10, 0.10, 0.10), "0", "4")

    # 3. Kinetic energy vs time
    ke_chart.ChartTitle = f"Re = {args.reynolds}: Mean kinetic energy"
    ke_chart.BottomAxisTitle = "Time (s)"
    ke_chart.LeftAxisTitle = "Mean KE (m²/s²)"
    ke_chart.ShowBottomAxisGrid = 1
    ke_chart.ShowLeftAxisGrid = 1
    ke_chart.ShowLegend = 1
    add_csv_series(ke_chart, "kinetic_energy.csv", "ke_hist", "time", "ke", "SPHExampleGPU", (0.83, 0.36, 0.16), "1")

    is_headless = "pvpython" in Path(sys.executable).name.lower()
    if is_headless:
        layout.SetSize(1800, 1100)
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = float(args.t_end)
    if sim_state.is_file():
        SetActiveView(particle_view)
    RenderAllViews()

    state_path = output / f"CavityComparison_Re{args.reynolds}.pvsm"
    png_path = output / f"CavityComparison_Re{args.reynolds}.png"
    SaveState(str(state_path.resolve()))
    if is_headless:
        SaveScreenshot(str(png_path.resolve()), layout, ImageResolution=[1800, 1100])
    else:
        SaveScreenshot(str(png_path.resolve()), layout)
    print(f"Saved ParaView state: {state_path}")
    print(f"Saved ParaView screenshot: {png_path}")
