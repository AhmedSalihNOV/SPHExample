"""Create a ParaView state and screenshot for SPHERIC Test 22 (Taylor-Green vortex).

Top panel: animated 2D bi-periodic vortex field colored by velocity magnitude.
Bottom left: average kinetic energy per unit mass vs Antuono & Marrone (2024).
Bottom right: dimensionless pressure at domain center (0.5L, 0.5L) vs analytical.
"""
import runpy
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
    Show,
)


def make_tg_plot(args):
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
        particle_view.CameraParallelScale = 0.56
        chart_root = layout.SplitViewVertical(particle_view, 0.52)
    else:
        layout = CreateLayout(name="SPHERIC Test 22")
        chart_root = 0

    csv_path = results / "taylor_green_comparison.csv"
    reader = CSVReader(registrationName="TaylorGreenComparison", FileName=[str(csv_path.resolve())])
    reader.UpdatePipeline()

    def build_chart(hint, title, x_col, x_label, y_label, sim_col, exact_col):
        chart = CreateView("XYChartView")
        AssignViewToLayout(view=chart, layout=layout, hint=hint)
        chart.ChartTitle = title
        chart.BottomAxisTitle = x_label
        chart.LeftAxisTitle = y_label
        chart.ShowBottomAxisGrid = 1
        chart.ShowLeftAxisGrid = 1
        chart.ShowLegend = 1
        disp = Show(reader, chart, "XYChartRepresentation")
        disp.UseIndexForXAxis = 0
        disp.XArrayName = x_col
        Render(chart)
        disp.SeriesVisibility = [sim_col, exact_col]
        disp.SeriesLabel = [sim_col, "SPHExampleGPU", exact_col, "Analytical (Antuono & Marrone, 2024)"]
        disp.SeriesColor = [sim_col, "0.12", "0.47", "0.71", exact_col, "0.10", "0.10", "0.10"]
        disp.SeriesLineStyle = [sim_col, "1", exact_col, "2"]
        disp.SeriesLineThickness = [sim_col, "2", exact_col, "2"]
        Render(chart)
        return chart

    ke_chart = build_chart(
        chart_root, f"{args.title} — Kinetic energy",
        "time", "Time t (s)", "Average KE per unit mass (m²/s²)",
        "ke_sim", "ke_exact",
    )
    p_hint = layout.SplitViewHorizontal(ke_chart, 0.5)
    build_chart(
        p_hint, "Center pressure p(0.5L, 0.5L) / (ρ₀ U₀²)",
        "acoustic_time", "Acoustic time t c₀ / L", "Dimensionless pressure p*",
        "p_center_sim", "p_center_exact",
    )

    layout.SetSize(1600, 1100)
    GetAnimationScene().UpdateAnimationUsingDataTimeSteps()
    RenderAllViews()

    state_path = output / "TaylorGreenComparison.pvsm"
    png_path = output / "TaylorGreenComparison.png"
    SaveState(str(state_path.resolve()))
    SaveScreenshot(str(png_path.resolve()), layout, ImageResolution=[1600, 1100])
    print(f"Saved ParaView state: {state_path}")
    print(f"Saved ParaView screenshot: {png_path}")
