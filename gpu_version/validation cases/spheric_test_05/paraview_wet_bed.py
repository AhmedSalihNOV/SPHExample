"""Create a ParaView state and screenshot for SPHERIC Test 05 (wet-bed dam break).

Top panel: animated 2D particle view zoomed on the Janosi et al. (2004) camera
window (0.38 <= x <= 1.04 m, 0 <= y <= 0.15 m), with a live experimental
free-surface polyline overlay that jumps to the closest experimental snapshot.
Bottom panels: three side-by-side free-surface profile charts comparing
SPHExampleGPU against the digitized experimental snapshots.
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


def _read_xy(path: Path):
    pts = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            pts.append((float(row["x_m"]), float(row["y_m"])))
    return pts


def make_wet_bed_plot(args):
    results = Path(args.results)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    snap_times = [float(t) for t in args.snapshot_times]

    sim_state = Path(args.simulation_state)
    if sim_state.is_file():
        runpy.run_path(str(sim_state.resolve()))
        render_views = [v for v in GetViews() if v.GetXMLName() == "RenderView"]
        if len(render_views) != 1:
            raise ValueError("Expected exactly one RenderView in the simulation state")
        particle_view = render_views[0]
        layout = GetLayout(particle_view)
        particle_view.InteractionMode = "2D"
        particle_view.CameraPosition = [0.71, 0.08, 2.0]
        particle_view.CameraFocalPoint = [0.71, 0.08, 0.0]
        particle_view.CameraViewUp = [0.0, 1.0, 0.0]
        particle_view.CameraParallelScale = 0.16

        # Overlay synchronized experimental free-surface polyline directly onto the particle view.
        snaps_data = []
        for idx, t_s in enumerate(snap_times, start=1):
            p = results / f"snap{idx}_exp.csv"
            if p.is_file():
                snaps_data.append((t_s, _read_xy(p)))
        if snaps_data:
            overlay = ProgrammableSource(registrationName="Exp. free surface (Janosi 2004)")
            overlay.OutputDataSetType = "vtkPolyData"
            times_list = [s[0] for s in snaps_data]
            overlay.ScriptRequestInformation = dedent(f"""\
                from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as pipeline
                times = {times_list!r}
                info = self.GetExecutive().GetOutputInformation(0)
                info.Set(pipeline.TIME_STEPS(), times, len(times))
                info.Set(pipeline.TIME_RANGE(), (times[0], times[-1]), 2)
                """)
            overlay.Script = dedent(f"""\
                import builtins
                from vtkmodules.vtkCommonCore import vtkPoints
                from vtkmodules.vtkCommonDataModel import vtkCellArray
                from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as pipeline
                snaps = {snaps_data!r}
                info = self.GetExecutive().GetOutputInformation(0)
                t = info.Get(pipeline.UPDATE_TIME_STEP()) if info.Has(pipeline.UPDATE_TIME_STEP()) else snaps[0][0]
                best = builtins.min(snaps, key=lambda s: abs(s[0] - t))
                pts = best[1]
                out = self.GetOutputDataObject(0)
                out.Initialize()
                vp, cells = vtkPoints(), vtkCellArray()
                for x, y in pts:
                    vp.InsertNextPoint(x, y, 0.02)
                # Split polyline across large jumps so entrapped air-pocket contours stay separate from the free surface.
                seg = []
                for k in range(len(pts)):
                    if seg:
                        dx = pts[k][0] - pts[k - 1][0]
                        dy = pts[k][1] - pts[k - 1][1]
                        if (dx * dx + dy * dy) > 0.04 * 0.04:
                            if len(seg) >= 2:
                                cells.InsertNextCell(len(seg))
                                for idx_pt in seg:
                                    cells.InsertCellPoint(idx_pt)
                            seg = []
                    seg.append(k)
                if len(seg) >= 2:
                    cells.InsertNextCell(len(seg))
                    for idx_pt in seg:
                        cells.InsertCellPoint(idx_pt)
                out.SetPoints(vp)
                out.SetLines(cells)
                """)
            overlay.UpdatePipeline(snap_times[min(3, len(snap_times) - 1)])
            disp_ov = Show(overlay, particle_view, "GeometryRepresentation")
            disp_ov.ColorArrayName = ["POINTS", ""]
            disp_ov.DiffuseColor = [1.0, 0.95, 0.15]
            disp_ov.AmbientColor = [1.0, 0.95, 0.15]
            disp_ov.Ambient = 1.0
            disp_ov.LineWidth = 3.0

        chart_root = layout.SplitViewVertical(particle_view, 0.52)
    else:
        layout = CreateLayout(name=f"SPHERIC Test 05 (d={args.wet_depth_mm} mm)")
        chart_root = 0

    chosen = [s for s in (2, 4, 6) if s <= len(snap_times)]
    charts = []
    prev_chart = None
    for idx_i in range(len(chosen)):
        chart = CreateView("XYChartView")
        if idx_i == 0:
            AssignViewToLayout(view=chart, layout=layout, hint=chart_root)
        else:
            frac = 1.0 / (len(chosen) - idx_i + 1)
            hint = layout.SplitViewHorizontal(prev_chart, frac)
            AssignViewToLayout(view=chart, layout=layout, hint=hint)
        prev_chart = chart
        charts.append(chart)

    for snap_id, chart in zip(chosen, charts):
        t_label = snap_times[snap_id - 1]

        chart.ChartTitle = f"d = {args.wet_depth_mm} mm | t = {t_label:.3f} s"
        chart.BottomAxisTitle = "x (m)"
        chart.LeftAxisTitle = "Free surface y (m)"
        chart.BottomAxisUseCustomRange = 1
        chart.BottomAxisRangeMinimum = 0.38
        chart.BottomAxisRangeMaximum = 1.04
        chart.LeftAxisUseCustomRange = 1
        chart.LeftAxisRangeMinimum = 0.0
        chart.LeftAxisRangeMaximum = 0.14
        chart.ShowBottomAxisGrid = 1
        chart.ShowLeftAxisGrid = 1
        chart.ShowLegend = 1

        exp_chart_file = f"snap{snap_id}_exp_env.csv" if (results / f"snap{snap_id}_exp_env.csv").is_file() else f"snap{snap_id}_exp.csv"
        for fname, label, color, lstyle, mstyle in (
            (f"snap{snap_id}_sim.csv", "SPHExampleGPU", (0.12, 0.47, 0.71), "1", "0"),
            (exp_chart_file, "Exp. (Janosi 2004)", (0.10, 0.10, 0.10), "0", "4"),
        ):
            csv_path = results / fname
            if not csv_path.is_file():
                continue
            reader = CSVReader(registrationName=f"snap{snap_id}_{label}", FileName=[str(csv_path.resolve())])
            reader.UpdatePipeline()
            disp = Show(reader, chart, "XYChartRepresentation")
            disp.UseIndexForXAxis = 0
            disp.XArrayName = "x_m"
            Render(chart)
            disp.SeriesVisibility = ["y_m"]
            disp.SeriesLabel = ["y_m", label]
            disp.SeriesColor = ["y_m", *(str(c) for c in color)]
            disp.SeriesLineStyle = ["y_m", lstyle]
            disp.SeriesLineThickness = ["y_m", "2"]
            disp.SeriesMarkerStyle = ["y_m", mstyle]
            if mstyle != "0":
                disp.SeriesMarkerSize = ["y_m", "7"]
            Render(chart)

    is_headless = "pvpython" in Path(sys.executable).name.lower()
    if is_headless:
        layout.SetSize(1800, 1100)
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = snap_times[min(3, len(snap_times) - 1)]
    if sim_state.is_file():
        SetActiveView(particle_view)
    RenderAllViews()

    state_path = output / f"WetBedComparison_d{args.wet_depth_mm}.pvsm"
    png_path = output / f"WetBedComparison_d{args.wet_depth_mm}.png"
    SaveState(str(state_path.resolve()))
    if is_headless:
        SaveScreenshot(str(png_path.resolve()), layout, ImageResolution=[1800, 1100])
    else:
        SaveScreenshot(str(png_path.resolve()), layout)
    print(f"Saved ParaView state: {state_path}")
    print(f"Saved ParaView screenshot: {png_path}")
