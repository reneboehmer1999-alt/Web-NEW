import tkinter as tk
from tkinter import ttk, colorchooser, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Arc
import math
import numpy as np

class ISOAnalysisWindow:
    """Window for analyzing ISO compliance of a curve"""
    def __init__(self, parent, curve_data, app_instance):
        self.window = tk.Toplevel(parent)
        self.window.title(f"ISO 6:1993 Analysis - {curve_data['name']}")
        self.window.geometry("1000x750")

        self.curve_data = curve_data
        self.app = app_instance

        # Auto-detect Base+Fog from first data point
        auto_base_fog = min(curve_data["y"]) if curve_data["y"] else 0.10
        self.base_plus_fog = tk.DoubleVar(value=auto_base_fog)

        # Create main container
        main_frame = tk.Frame(self.window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Top section: Parameters
        param_frame = tk.LabelFrame(main_frame, text="Analysis Parameters", padx=10, pady=10)
        param_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(param_frame, text="Base + Fog Density:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        base_fog_spinbox = tk.Spinbox(param_frame, from_=0.0, to=3.0, increment=0.01,
                                       textvariable=self.base_plus_fog, width=10, format="%.2f")
        base_fog_spinbox.grid(row=0, column=1, sticky="w", padx=5, pady=5)

        tk.Label(param_frame, text="(Auto-detected from lowest density point)",
                font=("Helvetica", 8), fg="gray").grid(row=0, column=2, sticky="w", padx=5, pady=5)

        analyze_btn = tk.Button(param_frame, text="Run Analysis", command=self.run_analysis,
                               bg="#4a90d9", fg="white", font=("Helvetica", 10, "bold"))
        analyze_btn.grid(row=0, column=3, padx=20, pady=5)

        # Visualization options
        viz_frame = tk.LabelFrame(main_frame, text="Visualization Options", padx=10, pady=5)
        viz_frame.pack(fill=tk.X, pady=(0, 10))

        self.show_iso_viz = tk.BooleanVar(value=True)
        self.show_ci_viz = tk.BooleanVar(value=True)
        self.show_fg_viz = tk.BooleanVar(value=True)

        tk.Checkbutton(viz_frame, text="Show ISO Speed Analysis (m, n, ΔD)", variable=self.show_iso_viz, command=self.run_analysis).pack(side=tk.LEFT, padx=10)
        tk.Checkbutton(viz_frame, text="Show Contrast Index Analysis (Arcs)", variable=self.show_ci_viz, command=self.run_analysis).pack(side=tk.LEFT, padx=10)
        tk.Checkbutton(viz_frame, text="Show Fractional Gradient Point", variable=self.show_fg_viz, command=self.run_analysis).pack(side=tk.LEFT, padx=10)

        # Middle section: Results panel
        results_frame = tk.LabelFrame(main_frame, text="Analysis Results", padx=10, pady=10)
        results_frame.pack(fill=tk.X, pady=(0, 10))
        results_frame.grid_columnconfigure(1, weight=1)

        # Create result labels
        self.result_labels = {}
        row = 0

        metrics = [
            ("Contrast Index (CI):", "ci"),
            ("Point m (D = Base+Fog + 0.10):", "point_m"),
            ("Point n (Log H + 1.30):", "point_n"),
            ("Measured ΔD:", "delta_d"),
            ("Target ΔD:", "target_d"),
            ("ISO Compliance:", "compliance"),
            ("", "spacer1"),
            ("Fractional Gradient Point (0.3Ḡ):", "fg_point"),
            ("Log Hm (Point m):", "log_hm"),
            ("Log Hfg (FG Point):", "log_hfg"),
            ("", "spacer2"),
            ("Effective Film Speed:", "effective_speed")
        ]

        for label_text, key in metrics:
            if "spacer" in key:
                row += 1
                continue
            tk.Label(results_frame, text=label_text, font=("Helvetica", 10)).grid(
                row=row, column=0, sticky="w", padx=5, pady=3)
            value_label = tk.Label(results_frame, text="--", font=("Helvetica", 10, "bold"))
            value_label.grid(row=row, column=1, sticky="w", padx=5, pady=3)
            self.result_labels[key] = value_label
            row += 1

        # Bottom section: Plot
        plot_frame = tk.LabelFrame(main_frame, text="Curve Analysis Visualization", padx=5, pady=5)
        plot_frame.pack(fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots(figsize=(9, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Initialize with analysis
        self.run_analysis()

    def calculate_contrast_index(self, x_data, y_data):
        """
        Calculate Contrast Index (CI) using a geometric method by finding an
        optimal pivot point that aligns low and high density points on the curve.
        This method is adapted from the logic in plotter.html.
        """
        if len(x_data) < 2:
            return None

        try:
            # The JS code assumes points are sorted by x. We sort explicitly to be robust.
            points = sorted(list(zip(x_data, y_data)), key=lambda p: p[0])
            if not points:
                return None
                
            d_min = min(p[1] for p in points)

            best_fit = {
                "error": float('inf'),
                "ci": None,
                "log_h_center": None,
                "d_min": d_min,
                "p_low": None,
                "p_high": None
            }

            # Define search range for the pivot's x-coordinate
            search_start = points[0][0] - 1.0
            search_end = points[-1][0] + 1.0
            
            # Iterate through potential pivot x-coordinates
            step = 0.01
            log_h_center = search_start
            while log_h_center < search_end:
                p_low = None
                p_high = None
                dist_low = float('inf')
                dist_high = float('inf')

                # Find the data points closest to the small and large arc radii
                for p in points:
                    dist = math.sqrt((p[0] - log_h_center)**2 + (p[1] - d_min)**2)
                    
                    if abs(dist - 0.2) < dist_low:
                        p_low = p
                        dist_low = abs(dist - 0.2)
                    
                    if abs(dist - 2.2) < dist_high:
                        p_high = p
                        dist_high = abs(dist - 2.2)

                if p_low and p_high and p_low[0] != p_high[0]:
                    # Check for division by zero for slope calculations
                    if (p_low[0] - log_h_center) == 0 or (p_high[0] - log_h_center) == 0:
                        log_h_center += step
                        continue

                    slope_low = (p_low[1] - d_min) / (p_low[0] - log_h_center)
                    slope_high = (p_high[1] - d_min) / (p_high[0] - log_h_center)
                    error = abs(slope_low - slope_high)

                    if error < best_fit["error"]:
                        best_fit["error"] = error
                        best_fit["ci"] = (p_high[1] - p_low[1]) / (p_high[0] - p_low[0])
                        best_fit["log_h_center"] = log_h_center
                        best_fit["p_low"] = p_low
                        best_fit["p_high"] = p_high
                
                log_h_center += step

            return best_fit

        except Exception:
            return None

    def calculate_fractional_gradient_point(self, x_data, y_data, avg_gradient):
        """Find point where gradient = 0.3 * average gradient"""
        target_gradient = 0.3 * avg_gradient

        # Calculate gradient at each point
        for i in range(len(x_data) - 1):
            x1, x2 = x_data[i], x_data[i + 1]
            y1, y2 = y_data[i], y_data[i + 1]

            if x2 == x1:
                continue

            local_gradient = (y2 - y1) / (x2 - x1)

            # Check if we're near the target gradient (in the toe region)
            if i < len(x_data) / 2:  # Only look in first half (toe)
                if abs(local_gradient - target_gradient) < 0.05:
                    # Interpolate for more precision
                    log_hfg = (x1 + x2) / 2
                    density_fg = (y1 + y2) / 2
                    return log_hfg, density_fg

        return None, None

    def calculate_delta_x(self, delta_d):
        """Calculate Delta X correction factor"""
        # ΔX = 0.83 - (0.86·ΔD) + (0.24·ΔD²)
        delta_x = 0.83 - (0.86 * delta_d) + (0.24 * delta_d * delta_d)
        return delta_x

    def run_analysis(self):
        """Perform comprehensive sensitometric analysis"""
        x_data = self.curve_data["x"]
        y_data = self.curve_data["y"]

        if len(x_data) < 2 or len(y_data) < 2:
            messagebox.showerror("Error", "Insufficient data points for analysis")
            return

        base_fog = self.base_plus_fog.get()

        # Find point m: density = base_fog + 0.10
        target_density_m = base_fog + 0.10
        log_hm = self.app.interpolate_log_h(y_data, x_data, target_density_m)

        if log_hm is None:
            messagebox.showerror("Error", "Could not find point m on curve. Check base+fog value.")
            return

        # Find point n: log_H = log_Hm + 1.30
        log_hn = log_hm + 1.30
        point_n_density = self.app.interpolate_density(x_data, y_data, log_hn)

        if point_n_density is None:
            messagebox.showerror("Error", "Could not find point n on curve. Curve may not extend far enough.")
            return

        # Calculate ΔD and CI
        delta_d = point_n_density - target_density_m
        ci_result = self.calculate_contrast_index(x_data, y_data)
        ci = ci_result['ci'] if ci_result else None

        # Check ISO compliance
        target_delta_d = 0.80
        compliance = abs(delta_d - target_delta_d) <= 0.05

        # Calculate Fractional Gradient point
        log_hfg, density_fg = self.calculate_fractional_gradient_point(x_data, y_data, ci if ci else delta_d/1.30)

        # Calculate Delta X
        delta_x = self.calculate_delta_x(delta_d)

        # Calculate effective film speed based on mode
        mode = self.app.exposure_mode.get()
        effective_speed_text = ""

        if mode == "absolute":
            # Absolute mode: Calculate speed directly from actual exposure
            # Use FG point or Delta X corrected point
            if log_hfg is not None:
                hfg = 10 ** log_hfg  # Convert back to lux-seconds
                # Find ISO-compliant speed from lookup table
                effective_speed = self.round_to_iso_speed(log_hfg)
                effective_speed_text = f"{effective_speed} (from FG point at {hfg:.3f} lxs)"
            else:
                # Fallback: use Delta X calculation
                hm = 10 ** log_hm
                hfg_calc = hm / (10 ** delta_x)
                effective_speed = self.round_to_iso_speed(math.log10(hfg_calc))
                effective_speed_text = f"{effective_speed} (from ΔX at {hfg_calc:.3f} lxs)"
                log_hfg = math.log10(hfg_calc)
                density_fg = target_density_m

        else:  # relative mode
            # Relative mode: Calculate speed relative to reference curve
            if hasattr(self.app, 'reference_curve') and self.app.reference_curve:
                if hasattr(self.app, 'reference_iso_speed') and self.app.reference_iso_speed:
                    ref_speed = self.app.reference_iso_speed
                    ref_curve = self.app.reference_curve

                    # Calculate exposure difference between this curve and reference
                    # at the FG points (or point m if FG not available)
                    ref_log_hfg = self.get_fg_point_from_curve(ref_curve)
                    if ref_log_hfg is None:
                        ref_log_hm = self.get_point_m_from_curve(ref_curve)
                        ref_log_hfg = ref_log_hm

                    current_fg = log_hfg if log_hfg is not None else log_hm

                    # Calculate exposure difference in stops
                    exposure_diff = current_fg - ref_log_hfg
                    # Each 0.3 log H = 1 stop, or use the actual difference
                    stops_difference = exposure_diff / 0.3

                    # Calculate effective speed
                    # If current curve requires more exposure, speed is lower
                    effective_speed_value = ref_speed / (2 ** stops_difference)
                    effective_speed = self.round_to_speed_value(effective_speed_value)
                    effective_speed_text = f"{effective_speed} (ref: {ref_speed}, Δ{stops_difference:+.2f} stops)"

                    # Use Delta X if FG point not found
                    if log_hfg is None:
                        hm = 10 ** log_hm
                        hfg_calc = hm / (10 ** delta_x)
                        log_hfg = math.log10(hfg_calc)
                        density_fg = target_density_m
                else:
                    effective_speed_text = "Reference curve has no box speed set"
            else:
                effective_speed_text = "N/A (Set reference curve in Relative mode)"

        # Update result labels
        self.result_labels["ci"].config(text=f"{ci:.3f}" if ci else "N/A")
        self.result_labels["point_m"].config(text=f"Log H = {log_hm:.3f}, D = {target_density_m:.3f}")
        self.result_labels["point_n"].config(text=f"Log H = {log_hn:.3f}, D = {point_n_density:.3f}")
        self.result_labels["delta_d"].config(text=f"{delta_d:.3f}", fg="green" if compliance else "red")
        self.result_labels["target_d"].config(text="0.80 ± 0.05")
        self.result_labels["compliance"].config(
            text="✓ ISO COMPLIANT" if compliance else "✗ NON-COMPLIANT",
            fg="green" if compliance else "red", font=("Helvetica", 10, "bold"))
        self.result_labels["fg_point"].config(
            text=f"Log H = {log_hfg:.3f}, D = {density_fg:.3f}" if log_hfg else "Could not determine")
        self.result_labels["log_hm"].config(text=f"{log_hm:.3f}")
        self.result_labels["log_hfg"].config(text=f"{log_hfg:.3f}" if log_hfg else "N/A")
        self.result_labels["effective_speed"].config(text=effective_speed_text)

        # Update plot
        self.update_plot(log_hm, target_density_m, log_hn, point_n_density,
                        base_fog, compliance, delta_d, log_hfg, density_fg, ci, ci_result)

    def get_fg_point_from_curve(self, curve):
        """Get FG point log H from a curve"""
        try:
            x_data = curve["x"]
            y_data = curve["y"]
            base_fog = min(y_data) if y_data else 0.10

            # Find point m
            target_density_m = base_fog + 0.10
            log_hm = self.app.interpolate_log_h(y_data, x_data, target_density_m)
            if log_hm is None:
                return None

            # Calculate CI
            ci_result = self.calculate_contrast_index(x_data, y_data)
            ci = ci_result['ci'] if ci_result else None
            if ci is None:
                return None

            # Find FG point
            log_hfg, _ = self.calculate_fractional_gradient_point(x_data, y_data, ci)
            return log_hfg
        except:
            return None

    def get_point_m_from_curve(self, curve):
        """Get point m log H from a curve"""
        try:
            x_data = curve["x"]
            y_data = curve["y"]
            base_fog = min(y_data) if y_data else 0.10

            target_density_m = base_fog + 0.10
            log_hm = self.app.interpolate_log_h(y_data, x_data, target_density_m)
            return log_hm
        except:
            return None

    def update_plot(self, log_hm, density_m, log_hn, density_n, base_fog, compliance, delta_d, log_hfg, density_fg, ci, ci_result):
        """Update the analysis plot with all points"""
        self.ax.clear()

        # Plot the curve
        self.ax.plot(self.curve_data["x"], self.curve_data["y"],
                    'o-', color=self.curve_data["color"], linewidth=2,
                    markersize=6, label=self.curve_data["name"], zorder=3)

        # --- CI Visualization (Arc Method) ---
        if self.show_ci_viz.get() and ci_result and all(k in ci_result and ci_result[k] is not None for k in ['log_h_center', 'd_min', 'p_low', 'p_high']):
            log_h_center = ci_result['log_h_center']
            d_min = ci_result['d_min']
            p_low = ci_result['p_low']
            p_high = ci_result['p_high']

            # Plot pivot point, p_low, and p_high
            self.ax.plot(log_h_center, d_min, 'kx', markersize=8, label='CI Pivot', zorder=4)
            self.ax.plot(p_low[0], p_low[1], 'mo', markersize=8, fillstyle='none', label='CI pLow/pHigh', zorder=5)
            self.ax.plot(p_high[0], p_high[1], 'mo', markersize=8, fillstyle='none', zorder=5)

            # Draw lines from pivot and the CI slope line
            self.ax.plot([log_h_center, p_low[0]], [d_min, p_low[1]], 'm--', linewidth=1, alpha=0.7)
            self.ax.plot([log_h_center, p_high[0]], [d_min, p_high[1]], 'm--', linewidth=1, alpha=0.7)
            self.ax.plot([p_low[0], p_high[0]], [p_low[1], p_high[1]], 'm-', linewidth=2, label=f'CI Slope Line', zorder=4)

            # Draw arcs (radii 0.2 and 2.2 -> diameters 0.4 and 4.4)
            arc_small = Arc((log_h_center, d_min), width=0.4, height=0.4, angle=0,
                            theta1=0, theta2=90, color='m', linestyle=':', linewidth=1.5, label='CI Arcs')
            arc_large = Arc((log_h_center, d_min), width=4.4, height=4.4, angle=0,
                            theta1=0, theta2=90, color='m', linestyle=':', linewidth=1.5)
            self.ax.add_patch(arc_small)
            self.ax.add_patch(arc_large)

        # Plot base + fog line
        self.ax.axhline(y=base_fog, color='gray', linestyle='--',
                       linewidth=1, label='Base + Fog', alpha=0.7)

        # --- ISO Speed Visualization ---
        if self.show_iso_viz.get():
            # Plot point m (ISO method)
            self.ax.plot(log_hm, density_m, 'ro', markersize=10,
                        label=f'Point m (ISO)', zorder=5)
            self.ax.annotate('m', xy=(log_hm, density_m), xytext=(10, 10),
                            textcoords='offset points', fontsize=12, fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.7))

            # Plot point n
            self.ax.plot(log_hn, density_n, 'bs', markersize=10,
                        label=f'Point n', zorder=5)
            self.ax.annotate('n', xy=(log_hn, density_n), xytext=(10, 10),
                            textcoords='offset points', fontsize=12, fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='blue', alpha=0.7))

            # Draw ΔD measurement line
            self.ax.plot([log_hn, log_hn], [density_m, density_n],
                        'g--' if compliance else 'r--', linewidth=2, alpha=0.7)
            mid_point = (density_m + density_n) / 2
            self.ax.annotate(f'ΔD = {delta_d:.3f}\nCI = {ci:.3f}' if ci else f'ΔD = {delta_d:.3f}',
                            xy=(log_hn, mid_point), xytext=(15, 0), textcoords='offset points',
                            fontsize=10, fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.4',
                                    facecolor='green' if compliance else 'red',
                                    alpha=0.7, edgecolor='black'))

            # Draw 1.30 log H span
            self.ax.plot([log_hm, log_hn], [density_m, density_m],
                        'purple', linewidth=2, alpha=0.5, linestyle=':')
            mid_log_h = (log_hm + log_hn) / 2
            self.ax.annotate('1.30 log H', xy=(mid_log_h, density_m),
                            xytext=(0, -20), textcoords='offset points',
                            fontsize=9, ha='center',
                            bbox=dict(boxstyle='round,pad=0.3',
                                    facecolor='purple', alpha=0.5))

            # Draw tolerance band
            target_n_density = density_m + 0.80
            tolerance = 0.05
            self.ax.axhspan(target_n_density - tolerance, target_n_density + tolerance,
                           alpha=0.2, color='green', label='Target ΔD tolerance')

        # --- Fractional Gradient Visualization ---
        if self.show_fg_viz.get() and log_hfg and density_fg:
            self.ax.plot(log_hfg, density_fg, 'g^', markersize=12,
                        label=f'FG Point (0.3Ḡ)', zorder=5)
            self.ax.annotate('fg', xy=(log_hfg, density_fg), xytext=(10, -15),
                            textcoords='offset points', fontsize=12, fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='green', alpha=0.7))

        self.ax.set_xlabel("Log Exposure (log H)", fontsize=11)
        self.ax.set_ylabel("Density (D)", fontsize=11)
        self.ax.set_title(f"Sensitometric Analysis - {self.curve_data['name']}",
                         fontsize=12, fontweight='bold')
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(loc='best', fontsize=8)

        self.canvas.draw()


class QuadrantAnalysisWindow:
    """Window for 4-quadrant tonal reproduction analysis"""
    def __init__(self, parent, curve_data, app_instance):
        self.window = tk.Toplevel(parent)
        self.window.title(f"Quadrant Analysis - {curve_data['name']}")
        self.window.geometry("1000x850")

        self.curve_data = curve_data
        self.app = app_instance

        # --- Parameters ---
        self.paper_ler = tk.DoubleVar(value=1.05)
        self.scene_lsbr = tk.DoubleVar(value=7.0) # in stops
        self.flare = tk.DoubleVar(value=0.4)

        # --- Main Layout ---
        main_frame = tk.Frame(self.window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        param_frame = tk.LabelFrame(main_frame, text="Analysis Parameters", padx=10, pady=10)
        param_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(param_frame, text="Paper LER:").grid(row=0, column=0, sticky="w", padx=5, pady=2)
        tk.Spinbox(param_frame, from_=0.5, to=2.0, increment=0.01, textvariable=self.paper_ler, width=8, format="%.2f").grid(row=0, column=1, sticky="w", padx=5, pady=2)
        
        tk.Label(param_frame, text="Scene LSBR (stops):").grid(row=0, column=2, sticky="w", padx=15, pady=2)
        tk.Spinbox(param_frame, from_=2, to=15, increment=0.1, textvariable=self.scene_lsbr, width=8, format="%.1f").grid(row=0, column=3, sticky="w", padx=5, pady=2)

        tk.Label(param_frame, text="Flare (log H):").grid(row=0, column=4, sticky="w", padx=15, pady=2)
        tk.Spinbox(param_frame, from_=0.0, to=1.0, increment=0.01, textvariable=self.flare, width=8, format="%.2f").grid(row=0, column=5, sticky="w", padx=5, pady=2)

        redraw_btn = tk.Button(param_frame, text="Redraw Plot", command=self.run_analysis, bg="#4a90d9", fg="white")
        redraw_btn.grid(row=0, column=6, padx=20)

        # --- Plot ---
        plot_frame = tk.Frame(main_frame)
        plot_frame.pack(fill=tk.BOTH, expand=True)
        self.fig, self.axes = plt.subplots(2, 2, figsize=(9, 9))
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.run_analysis()

    def _linspace(self, start, stop, num):
        if num < 2: return [start] if num == 1 else []
        step = (stop - start) / (num - 1)
        return [start + i * step for i in range(num)]

    def run_analysis(self):
        self.draw_plot(self.paper_ler.get(), self.scene_lsbr.get(), self.flare.get())

    def draw_plot(self, paper_ler, scene_lsbr_stops, flare):
        for ax_row in self.axes:
            for ax in ax_row:
                ax.clear()

        x_film, y_film = self.curve_data["x"], self.curve_data["y"]
        if len(x_film) < 2: return

        scene_lsbr_log = scene_lsbr_stops * 0.301

        # --- Calculations ---
        d_min_film = min(y_film)
        d_max_film = max(y_film)
        
        # Define useful negative density range based on paper
        nd_start = d_min_film + 0.1
        nd_end = nd_start + paper_ler
        
        # Find corresponding exposure points on film
        log_h_start = self.app.interpolate_log_h(y_film, x_film, nd_start)
        log_h_end = self.app.interpolate_log_h(y_film, x_film, nd_end)

        if log_h_start is None or log_h_end is None:
            messagebox.showwarning("Warning", "The curve does not fully cover the density range required by the selected Paper LER. Results may be inaccurate.")
            log_h_start = log_h_start or min(x_film)
            log_h_end = log_h_end or max(x_film)

        film_log_h_range = log_h_end - log_h_start
        if film_log_h_range <= flare:
            messagebox.showerror("Error", "Flare must be smaller than the film's usable log H range.")
            return

        # --- Setup Axes ---
        ax_film = self.axes[0, 1]
        ax_paper = self.axes[0, 0]
        ax_repro = self.axes[1, 0]
        ax_flare = self.axes[1, 1]

        # --- Q1: Camera & Flare (Bottom Right) ---
        scene_axis = self._linspace(0, scene_lsbr_log, 100)
        
        # Flare model: I_film = k * L_scene + I_flare
        # Map scene luminance range to the usable film exposure range
        L_scene_max = 10**scene_lsbr_log
        H_film_start = 10**log_h_start
        H_film_end = 10**log_h_end

        # Add flare as a constant exposure added to the scene exposure range
        # The total range on film is compressed by flare
        log_h_range_on_film = film_log_h_range - flare
        if log_h_range_on_film <= 0:
            messagebox.showerror("Error", "Flare cannot be greater than or equal to the film's Log H range.")
            return
        
        # Map scene log range [0, scene_lsbr_log] to film log H range [log_h_start, log_h_start + log_h_range_on_film]
        # This is a simplified model where flare compresses the range linearly in log space.
        log_h_on_film = [log_h_start + (s / scene_lsbr_log) * log_h_range_on_film for s in scene_axis]

        ax_flare.plot(scene_axis, log_h_on_film, 'k-')
        ax_flare.set_title("I: Camera & Flare")
        ax_flare.set_xlabel("Log Scene Luminance")
        ax_flare.set_ylabel("Log Exposure on Film")
        ax_flare.invert_xaxis()
        ax_flare.invert_yaxis()
        ax_flare.grid(True, alpha=0.5)

        # --- Q2: Film Curve (Top Right) ---
        ax_film.plot(x_film, y_film, 'k-')
        ax_film.set_title("II: Film Characteristic")
        ax_film.set_xlabel("Log Exposure on Film")
        ax_film.set_ylabel("Negative Density")
        ax_film.grid(True, alpha=0.5)

        # --- Q3: Paper Curve (Top Left) ---
        neg_d_axis = self._linspace(d_min_film, d_max_film, 100)
        print_d_min, print_d_max = 0.05, 1.8
        paper_curve = [print_d_max - (d - nd_start) * (print_d_max - print_d_min) / paper_ler for d in neg_d_axis]
        paper_curve = [max(print_d_min, min(print_d_max, d)) for d in paper_curve]
        ax_paper.plot(neg_d_axis, paper_curve, 'k-')
        ax_paper.set_title("III: Paper Characteristic")
        ax_paper.set_xlabel("Negative Density")
        ax_paper.set_ylabel("Print Reflection Density")
        ax_paper.invert_xaxis()
        ax_paper.grid(True, alpha=0.5)

        # --- Q4: Tone Reproduction (Bottom Left) ---
        final_print_densities = []
        for log_h in log_h_on_film:
            neg_d = self.app.interpolate_density(x_film, y_film, log_h)
            if neg_d is None: neg_d = d_min_film
            print_d = print_d_max - (neg_d - nd_start) * (print_d_max - print_d_min) / paper_ler
            final_print_densities.append(max(print_d_min, min(print_d_max, print_d)))
        ax_repro.plot(scene_axis, final_print_densities, 'k-')
        ax_repro.set_title("IV: Final Tone Reproduction")
        ax_repro.set_xlabel("Log Scene Luminance")
        ax_repro.set_ylabel("Print Reflection Density")
        ax_repro.invert_yaxis()
        ax_repro.grid(True, alpha=0.5)

        # --- Trace lines ---
        scene_min, scene_max = 0, scene_lsbr_log
        log_h_min, log_h_max = min(log_h_on_film), max(log_h_on_film)
        neg_d_for_h_min = self.app.interpolate_density(x_film, y_film, log_h_min) or d_min_film
        neg_d_for_h_max = self.app.interpolate_density(x_film, y_film, log_h_max) or d_min_film
        print_d_for_neg_min = print_d_max - (neg_d_for_h_min - nd_start) * (print_d_max - print_d_min) / paper_ler
        print_d_for_neg_max = print_d_max - (neg_d_for_h_max - nd_start) * (print_d_max - print_d_min) / paper_ler

        # Trace shadow
        ax_flare.plot([scene_max, scene_max], [ax_flare.get_ylim()[0], log_h_min], 'g:')
        ax_flare.plot([ax_flare.get_xlim()[0], scene_max], [log_h_min, log_h_min], 'g:')
        ax_film.plot([log_h_min, log_h_min], [ax_film.get_ylim()[0], neg_d_for_h_min], 'g:')
        ax_film.plot([log_h_min, ax_film.get_xlim()[1]], [neg_d_for_h_min, neg_d_for_h_min], 'g:')
        ax_paper.plot([neg_d_for_h_min, neg_d_for_h_min], [ax_paper.get_ylim()[0], print_d_for_neg_min], 'g:')
        ax_paper.plot([ax_paper.get_xlim()[0], neg_d_for_h_min], [print_d_for_neg_min, print_d_for_neg_min], 'g:')
        ax_repro.plot([scene_max, scene_max], [ax_repro.get_ylim()[0], print_d_for_neg_min], 'g:')

        # Trace highlight
        ax_flare.plot([scene_min, scene_min], [ax_flare.get_ylim()[0], log_h_max], 'r:')
        ax_flare.plot([ax_flare.get_xlim()[0], scene_min], [log_h_max, log_h_max], 'r:')
        ax_film.plot([log_h_max, log_h_max], [ax_film.get_ylim()[0], neg_d_for_h_max], 'r:')
        ax_film.plot([log_h_max, ax_film.get_xlim()[1]], [neg_d_for_h_max, neg_d_for_h_max], 'r:')
        ax_paper.plot([neg_d_for_h_max, neg_d_for_h_max], [ax_paper.get_ylim()[0], print_d_for_neg_max], 'r:')
        ax_paper.plot([ax_paper.get_xlim()[0], neg_d_for_h_max], [print_d_for_neg_max, print_d_for_neg_max], 'r:')
        ax_repro.plot([scene_min, scene_min], [ax_repro.get_ylim()[0], print_d_for_neg_max], 'r:')

        # --- Share axes limits for alignment ---
        ax_film.sharey(ax_paper)
        ax_repro.sharex(ax_flare)
        ax_repro.sharey(ax_paper) # This will align print densities
        ax_film.sharex(ax_flare) # This will align log exposures

        self.fig.tight_layout()
        self.canvas.draw()


class CurveControlFrame(tk.Frame):
    """A custom widget in the sidebar to control a single curve."""
    def __init__(self, master, curve_data, app_instance):
        super().__init__(master, bd=2, relief=tk.GROOVE)
        self.pack(fill=tk.BOTH, expand=True, pady=5, padx=5)

        self.curve_data = curve_data
        self.app = app_instance

        # Configure grid
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        # Header frame
        header_frame = tk.Frame(self)
        header_frame.grid(row=0, column=0, sticky="ew", padx=5, pady=5)
        header_frame.grid_columnconfigure(1, weight=1)

        self.toggle_button = ttk.Button(header_frame, text="▶", width=3, command=self.toggle_details)
        self.toggle_button.grid(row=0, column=0)

        self.name_var = tk.StringVar(value=self.curve_data["name"])
        self.name_entry = tk.Entry(header_frame, textvariable=self.name_var, font=("Helvetica", 10, "bold"))
        self.name_entry.grid(row=0, column=1, sticky="ew", padx=5)
        self.name_var.trace_add("write", self.update_curve)

        # Selection checkbox for quadrant system
        self.selected_var = tk.BooleanVar(value=False)
        select_cb = tk.Checkbutton(header_frame, variable=self.selected_var, command=self.on_select)
        select_cb.grid(row=0, column=2, padx=2)

        # Reference indicator
        self.ref_label = tk.Label(header_frame, text="", fg="green", font=("Helvetica", 8, "bold"))
        self.ref_label.grid(row=0, column=3, padx=2)
        self.update_ref_indicator()

        delete_button = tk.Button(header_frame, text="X", fg="red", command=self.delete_curve, width=3)
        delete_button.grid(row=0, column=4, padx=2)

        # Details frame
        self.details_frame = tk.Frame(self)
        self.details_frame.grid_columnconfigure(0, weight=1)

        tk.Label(self.details_frame, text="X Data (Log H):").grid(row=0, column=0, sticky="w", padx=5, pady=(5,0))
        self.x_data_text = tk.Text(self.details_frame, height=3, wrap=tk.WORD)
        self.x_data_text.insert("1.0", ", ".join(map(str, self.curve_data["x"])))
        self.x_data_text.grid(row=1, column=0, sticky="ew", padx=5, pady=2)
        self.x_data_text.bind("<KeyRelease>", self.update_curve)

        tk.Label(self.details_frame, text="Y Data (Density):").grid(row=2, column=0, sticky="w", padx=5, pady=(5,0))
        self.y_data_text = tk.Text(self.details_frame, height=3, wrap=tk.WORD)
        self.y_data_text.insert("1.0", ", ".join(map(str, self.curve_data["y"])))
        self.y_data_text.grid(row=3, column=0, sticky="ew", padx=5, pady=2)
        self.y_data_text.bind("<KeyRelease>", self.update_curve)

        # Style controls
        style_frame = tk.Frame(self.details_frame)
        style_frame.grid(row=4, column=0, sticky="ew", padx=5, pady=5)
        style_frame.grid_columnconfigure(1, weight=1)

        tk.Label(style_frame, text="Line Style:").grid(row=0, column=0, sticky="w", pady=2)
        self.linestyle_var = tk.StringVar(value=self.curve_data.get("linestyle", "solid"))
        linestyle_combo = ttk.Combobox(style_frame, textvariable=self.linestyle_var, state="readonly", width=15)
        linestyle_combo['values'] = ('solid', 'dashed', 'dotted', 'dashdot', 'dash-dot-dot', 'loosely dashed', 'densely dotted')
        linestyle_combo.grid(row=0, column=1, sticky="ew", padx=5, pady=2)
        linestyle_combo.bind("<<ComboboxSelected>>", self.update_curve)

        # Buttons frame
        buttons_frame = tk.Frame(self.details_frame)
        buttons_frame.grid(row=5, column=0, sticky="ew", padx=5, pady=(5,10))
        buttons_frame.grid_columnconfigure(0, weight=1)
        buttons_frame.grid_columnconfigure(1, weight=1)
        buttons_frame.grid_columnconfigure(2, weight=1)
        buttons_frame.grid_columnconfigure(3, weight=1)

        color_button = tk.Button(buttons_frame, text="Color", command=self.change_color)
        color_button.grid(row=0, column=0, sticky="ew", padx=2)

        # Only show reference button in relative mode
        self.ref_button = tk.Button(buttons_frame, text="Set Reference", command=self.set_as_reference,
                              bg="#2ecc71", fg="white", font=("Helvetica", 8, "bold"))
        self.ref_button.grid(row=0, column=1, sticky="ew", padx=2)
        self.update_ref_button_visibility()

        iso_button = tk.Button(buttons_frame, text="Analysis", command=self.open_iso_analysis,
                              bg="#4a90d9", fg="white", font=("Helvetica", 8, "bold"))
        iso_button.grid(row=0, column=2, sticky="ew", padx=2)

        quad_button = tk.Button(buttons_frame, text="Quadrant", command=self.open_quadrant_analysis,
                               bg="#f39c12", fg="white", font=("Helvetica", 8, "bold"))
        quad_button.grid(row=0, column=3, sticky="ew", padx=2)

    def update_ref_button_visibility(self):
        """Show/hide reference button based on mode"""
        if self.app.exposure_mode.get() == "relative":
            self.ref_button.grid()
        else:
            self.ref_button.grid_remove()

    def update_ref_indicator(self):
        """Update the reference curve indicator"""
        if hasattr(self.app, 'reference_curve') and self.app.reference_curve == self.curve_data:
            self.ref_label.config(text="★ REF")
        else:
            self.ref_label.config(text="")

    def set_as_reference(self):
        """Set this curve as the ISO-compliant reference curve"""
        # Ask for ISO box speed
        dialog = tk.Toplevel(self.app.window)
        dialog.title("Set Reference Curve")
        dialog.geometry("350x150")
        dialog.transient(self.app.window)
        dialog.grab_set()

        tk.Label(dialog, text=f"Setting '{self.curve_data['name']}' as reference",
                font=("Helvetica", 10, "bold")).pack(pady=10)
        tk.Label(dialog, text="Enter ISO box speed for this curve:").pack(pady=5)

        speed_var = tk.StringVar(value="125")
        speed_entry = tk.Entry(dialog, textvariable=speed_var, width=10, font=("Helvetica", 12))
        speed_entry.pack(pady=5)
        speed_entry.focus()
        speed_entry.select_range(0, tk.END)

        def confirm():
            try:
                speed = int(speed_var.get())
                self.app.reference_curve = self.curve_data
                self.app.reference_iso_speed = speed
                # Update all curve indicators
                for widget in self.app.scrollable_frame.winfo_children():
                    if isinstance(widget, CurveControlFrame):
                        widget.update_ref_indicator()
                dialog.destroy()
                messagebox.showinfo("Reference Set",
                    f"'{self.curve_data['name']}' set as reference at ISO {speed}\n\n"
                    f"All other curves will calculate speeds relative to this.")
            except ValueError:
                messagebox.showerror("Error", "Please enter a valid ISO speed number")

        speed_entry.bind('<Return>', lambda e: confirm())

        tk.Button(dialog, text="Set as Reference", command=confirm,
                 bg="#2ecc71", fg="white", font=("Helvetica", 10, "bold")).pack(pady=10)

    def open_quadrant_analysis(self):
        """Open 4-quadrant analysis window"""
        QuadrantAnalysisWindow(self.app.window, self.curve_data, self.app)

    def open_iso_analysis(self):
        """Open analysis window"""
        ISOAnalysisWindow(self.app.window, self.curve_data, self.app)

    def toggle_details(self):
        if self.details_frame.winfo_viewable():
            self.details_frame.grid_forget()
            self.toggle_button.config(text="▶")
        else:
            self.details_frame.grid(row=1, column=0, sticky="ew", pady=(0, 5))
            self.toggle_button.config(text="▼")
        self.app.window.after(50, self.app.update_scroll_region)

    def change_color(self):
        color_code = colorchooser.askcolor(title="Choose color")
        if color_code and color_code[1]:
            self.curve_data["color"] = color_code[1]
            self.app.redraw_plot()

    def update_curve(self, *args):
        self.curve_data["name"] = self.name_var.get()
        self.curve_data["linestyle"] = self.linestyle_var.get()
        try:
            x_data_str = self.x_data_text.get("1.0", tk.END).strip()
            y_data_str = self.y_data_text.get("1.0", tk.END).strip()
            x_data = [float(item.strip()) for item in x_data_str.split(',') if item.strip()]
            y_data = [float(item.strip()) for item in y_data_str.split(',') if item.strip()]
            if len(x_data) == len(y_data):
                self.curve_data["x"] = x_data
                self.curve_data["y"] = y_data
        except (ValueError, IndexError):
            pass
        self.app.redraw_plot()

    def on_select(self):
        if self.selected_var.get():
            self.app.selected_film_curve = self.curve_data
        else:
            if self.app.selected_film_curve == self.curve_data:
                self.app.selected_film_curve = None

    def delete_curve(self):
        if messagebox.askyesno("Confirm Delete", f"Are you sure you want to delete '{self.curve_data['name']}'?"):
            # Clear reference if this was the reference curve
            if hasattr(self.app, 'reference_curve') and self.app.reference_curve == self.curve_data:
                self.app.reference_curve = None
                self.app.reference_iso_speed = None
            # Clear selection if this was the selected curve
            if hasattr(self.app, 'selected_film_curve') and self.app.selected_film_curve == self.curve_data:
                self.app.selected_film_curve = None
            self.app.curves.remove(self.curve_data)
            self.destroy()
            self.app.redraw_plot()
            self.app.window.after(50, self.app.update_scroll_region)


class QuadrantSystemWindow:
    """Window for the Quadrant System (Jones Diagram)"""
    def __init__(self, parent, app_instance):
        self.window = tk.Toplevel(parent)
        self.window.title("Quadrant System - Photographic Reproduction")
        self.window.geometry("1200x900")

        self.app = app_instance

        # Parameters with default values
        self.flare = tk.DoubleVar(value=4.0)  # 4% flare
        self.k_value = tk.DoubleVar(value=12.5)  # Standard K for reflected light meter
        self.scene_lum_range = tk.DoubleVar(value=6.6)  # Scene luminance range in log units
        self.exposure_compensation = tk.DoubleVar(value=0)  # in stops

        # Create UI
        self.create_ui()

    def create_ui(self):
        # Control panel
        control_frame = tk.Frame(self.window)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

        # Parameters
        tk.Label(control_frame, text="Flare (%):").grid(row=0, column=0, sticky="e", padx=5)
        tk.Spinbox(control_frame, from_=0, to=20, increment=0.5, textvariable=self.flare,
                  width=8, format="%.1f").grid(row=0, column=1, sticky="w")

        tk.Label(control_frame, text="K Value:").grid(row=0, column=2, sticky="e", padx=5)
        tk.Spinbox(control_frame, from_=10, to=15, increment=0.1, textvariable=self.k_value,
                  width=8, format="%.1f").grid(row=0, column=3, sticky="w")

        tk.Label(control_frame, text="Scene Range (log):").grid(row=1, column=0, sticky="e", padx=5)
        tk.Scale(control_frame, from_=2, to=10, resolution=0.1, orient=tk.HORIZONTAL,
                variable=self.scene_lum_range, length=150).grid(row=1, column=1, sticky="w")

        tk.Label(control_frame, text="Exposure Comp (stops):").grid(row=1, column=2, sticky="e", padx=5)
        tk.Scale(control_frame, from_=-3, to=3, resolution=0.1, orient=tk.HORIZONTAL,
                variable=self.exposure_compensation, length=150).grid(row=1, column=3, sticky="w")

        # Curve selection
        select_frame = tk.LabelFrame(control_frame, text="Selected Curves", padx=10, pady=5)
        select_frame.grid(row=2, column=0, columnspan=4, sticky="ew", pady=10)

        self.film_label = tk.Label(select_frame, text="Film: None", fg="blue")
        self.film_label.grid(row=0, column=0, padx=10)

        self.paper_label = tk.Label(select_frame, text="Paper: None", fg="green")
        self.paper_label.grid(row=0, column=1, padx=10)

        # Redraw button
        tk.Button(control_frame, text="Redraw Plot", command=self.redraw_quadrant,
                 bg="#4a90d9", fg="white", font=("Helvetica", 10, "bold")).grid(row=3, column=0, columnspan=4, pady=10)

        # Plot area
        self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 9))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.window)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Update curve labels
        self.update_curve_labels()

        # Initial plot
        self.redraw_quadrant()

    def update_curve_labels(self):
        """Update the labels showing selected curves"""
        if self.app.selected_film_curve:
            self.film_label.config(text=f"Film: {self.app.selected_film_curve['name']}")
        else:
            self.film_label.config(text="Film: None selected")

        if self.app.selected_paper_curve:
            self.paper_label.config(text=f"Paper: {self.app.selected_paper_curve['name']}")
        else:
            self.paper_label.config(text="Paper: None selected")

    def redraw_quadrant(self):
        """Redraw the complete quadrant system"""
        # Clear all axes
        for ax in self.axes.flat:
            ax.clear()

        # Update labels
        self.update_curve_labels()

        # Check if we have the required curves
        if not self.app.selected_film_curve:
            self.axes[0, 0].text(0.5, 0.5, "No film curve selected\nSelect a curve in Film tab",
                                ha='center', va='center', fontsize=12)
            self.canvas.draw()
            return

        if not self.app.selected_paper_curve:
            self.axes[0, 0].text(0.5, 0.5, "No paper curve selected\nSelect a curve in Paper tab",
                                ha='center', va='center', fontsize=12)
            self.canvas.draw()
            return

        # Get parameters
        flare_pct = self.flare.get() / 100.0
        scene_range = self.scene_lum_range.get()
        exp_comp = self.exposure_compensation.get()

        # Define scene luminance range (log scale)
        scene_log_lum = np.linspace(0, scene_range, 100)

        # QUADRANT 1 (Top-Left): Scene Luminance → Camera Exposure (with flare)
        exposure_log = scene_log_lum * (1 - flare_pct) + exp_comp * 0.3

        ax1 = self.axes[0, 0]
        ax1.plot(scene_log_lum, exposure_log, 'b-', linewidth=2, label='Flare + Exposure')
        ax1.set_xlabel("Log Scene Luminance", fontsize=10)
        ax1.set_ylabel("Log Camera Exposure", fontsize=10)
        ax1.set_title("Q1: Scene → Exposure (with Flare)", fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # QUADRANT 2 (Top-Right): Camera Exposure → Film Density
        film_curve = self.app.selected_film_curve
        film_x = np.array(film_curve['x'])
        film_y = np.array(film_curve['y'])

        # Interpolate film response
        film_density = np.interp(exposure_log, film_x, film_y, left=film_y[0], right=film_y[-1])

        ax2 = self.axes[0, 1]
        ax2.plot(exposure_log, film_density, 'r-', linewidth=2, label=film_curve['name'])
        ax2.plot(film_x, film_y, 'ro', markersize=4, alpha=0.5)
        ax2.set_xlabel("Log Camera Exposure", fontsize=10)
        ax2.set_ylabel("Film Density", fontsize=10)
        ax2.set_title("Q2: Exposure → Film Density", fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        # QUADRANT 3 (Bottom-Right): Film Density → Paper Exposure (Transfer)
        ax3 = self.axes[1, 1]
        ax3.plot(film_density, film_density, 'g--', linewidth=2, label='Transfer (45° line)')
        ax3.set_xlabel("Film Density (Negative)", fontsize=10)
        ax3.set_ylabel("Paper Log Exposure", fontsize=10)
        ax3.set_title("Q3: Film Density → Paper Exposure", fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        # QUADRANT 4 (Bottom-Left): Paper Exposure → Print Density
        paper_curve = self.app.selected_paper_curve
        paper_x = np.array(paper_curve['x'])
        paper_y = np.array(paper_curve['y'])

        # Interpolate paper response
        print_density = np.interp(film_density, paper_x, paper_y, left=paper_y[0], right=paper_y[-1])

        ax4 = self.axes[1, 0]
        ax4.plot(print_density, film_density, 'm-', linewidth=2, label=paper_curve['name'])
        ax4.plot(paper_y, paper_x, 'mo', markersize=4, alpha=0.5)
        ax4.set_xlabel("Print Reflection Density", fontsize=10)
        ax4.set_ylabel("Paper Log Exposure", fontsize=10)
        ax4.set_title("Q4: Paper Exposure → Print Density", fontweight='bold')
        ax4.grid(True, alpha=0.3)
        ax4.legend()

        # Add overall title
        self.fig.suptitle("Quadrant System - Complete Photographic Reproduction Chain",
                         fontsize=14, fontweight='bold')

        plt.tight_layout()
        self.canvas.draw()


class PaperCurveControlFrame(tk.Frame):
    """A custom widget in the sidebar to control a single paper curve."""
    def __init__(self, master, curve_data, app_instance):
        super().__init__(master, bd=2, relief=tk.GROOVE)
        self.pack(fill=tk.BOTH, expand=True, pady=5, padx=5)

        self.curve_data = curve_data
        self.app = app_instance

        # Configure grid
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        # Header frame
        header_frame = tk.Frame(self)
        header_frame.grid(row=0, column=0, sticky="ew", padx=5, pady=5)
        header_frame.grid_columnconfigure(1, weight=1)

        self.toggle_button = ttk.Button(header_frame, text="▶", width=3, command=self.toggle_details)
        self.toggle_button.grid(row=0, column=0)

        self.name_var = tk.StringVar(value=self.curve_data["name"])
        self.name_entry = tk.Entry(header_frame, textvariable=self.name_var, font=("Helvetica", 10, "bold"))
        self.name_entry.grid(row=0, column=1, sticky="ew", padx=5)
        self.name_var.trace_add("write", self.update_curve)

        # Selection checkbox for quadrant system
        self.selected_var = tk.BooleanVar(value=False)
        select_cb = tk.Checkbutton(header_frame, variable=self.selected_var, command=self.on_select)
        select_cb.grid(row=0, column=2, padx=2)

        delete_button = tk.Button(header_frame, text="X", fg="red", command=self.delete_curve, width=3)
        delete_button.grid(row=0, column=3, padx=2)

        # Details frame
        self.details_frame = tk.Frame(self)
        self.details_frame.grid_columnconfigure(0, weight=1)

        tk.Label(self.details_frame, text="X Data (Log Exposure):").grid(row=0, column=0, sticky="w", padx=5, pady=(5,0))
        self.x_data_text = tk.Text(self.details_frame, height=3, wrap=tk.WORD)
        self.x_data_text.insert("1.0", ", ".join(map(str, self.curve_data["x"])))
        self.x_data_text.grid(row=1, column=0, sticky="ew", padx=5, pady=2)
        self.x_data_text.bind("<KeyRelease>", self.update_curve)

        tk.Label(self.details_frame, text="Y Data (Reflection Density):").grid(row=2, column=0, sticky="w", padx=5, pady=(5,0))
        self.y_data_text = tk.Text(self.details_frame, height=3, wrap=tk.WORD)
        self.y_data_text.insert("1.0", ", ".join(map(str, self.curve_data["y"])))
        self.y_data_text.grid(row=3, column=0, sticky="ew", padx=5, pady=2)
        self.y_data_text.bind("<KeyRelease>", self.update_curve)

        # Style controls
        style_frame = tk.Frame(self.details_frame)
        style_frame.grid(row=4, column=0, sticky="ew", padx=5, pady=5)
        style_frame.grid_columnconfigure(1, weight=1)

        tk.Label(style_frame, text="Line Style:").grid(row=0, column=0, sticky="w", pady=2)
        self.linestyle_var = tk.StringVar(value=self.curve_data.get("linestyle", "solid"))
        linestyle_combo = ttk.Combobox(style_frame, textvariable=self.linestyle_var, state="readonly", width=15)
        linestyle_combo['values'] = ('solid', 'dashed', 'dotted', 'dashdot')
        linestyle_combo.grid(row=0, column=1, sticky="ew", padx=5, pady=2)
        linestyle_combo.bind("<<ComboboxSelected>>", self.update_curve)

        # Color button
        color_button = tk.Button(self.details_frame, text="Change Color", command=self.change_color)
        color_button.grid(row=5, column=0, sticky="ew", padx=5, pady=5)

    def toggle_details(self):
        if self.details_frame.winfo_viewable():
            self.details_frame.grid_forget()
            self.toggle_button.config(text="▶")
        else:
            self.details_frame.grid(row=1, column=0, sticky="ew", pady=(0, 5))
            self.toggle_button.config(text="▼")
        self.app.window.after(50, self.app.update_scroll_region_paper)

    def change_color(self):
        color_code = colorchooser.askcolor(title="Choose color")
        if color_code and color_code[1]:
            self.curve_data["color"] = color_code[1]
            self.app.redraw_plot()

    def update_curve(self, *args):
        self.curve_data["name"] = self.name_var.get()
        self.curve_data["linestyle"] = self.linestyle_var.get()
        try:
            x_data_str = self.x_data_text.get("1.0", tk.END).strip()
            y_data_str = self.y_data_text.get("1.0", tk.END).strip()
            x_data = [float(item.strip()) for item in x_data_str.split(',') if item.strip()]
            y_data = [float(item.strip()) for item in y_data_str.split(',') if item.strip()]
            if len(x_data) == len(y_data):
                self.curve_data["x"] = x_data
                self.curve_data["y"] = y_data
        except (ValueError, IndexError):
            pass
        self.app.redraw_plot()

    def on_select(self):
        if self.selected_var.get():
            self.app.selected_paper_curve = self.curve_data
        else:
            if self.app.selected_paper_curve == self.curve_data:
                self.app.selected_paper_curve = None

    def delete_curve(self):
        if messagebox.askyesno("Confirm Delete", f"Are you sure you want to delete '{self.curve_data['name']}'?"):
            if self.app.selected_paper_curve == self.curve_data:
                self.app.selected_paper_curve = None
            self.app.paper_curves.remove(self.curve_data)
            self.destroy()
            self.app.redraw_plot()
            self.app.window.after(50, self.app.update_scroll_region_paper)


class SensitometricPlotter:
    def __init__(self, root_window):
        self.window = root_window
        self.window.title("Multi-Curve Sensitometric Plotter")
        self.window.geometry("1200x750")

        self.curves = []  # Film curves
        self.paper_curves = []  # Paper curves
        self.next_curve_num = 1
        self.next_paper_num = 1
        self.sidebar_visible = True
        self.show_markers = tk.BooleanVar(value=True)

        # Exposure input mode (absolute = lxs, relative = relative steps)
        self.exposure_mode = tk.StringVar(value="relative")

        # Reference curve for relative speed calculations
        self.reference_curve = None
        self.reference_iso_speed = None

        # Selected curves for quadrant system
        self.selected_film_curve = None
        self.selected_paper_curve = None

        # Linestyle mapping
        self.linestyle_map = {
            'solid': '-',
            'dashed': '--',
            'dotted': ':',
            'dashdot': '-.',
            'dash-dot-dot': (0, (3, 1, 1, 1, 1, 1)),
            'loosely dashed': (0, (5, 10)),
            'densely dotted': (0, (1, 1))
        }

        # --- Create and configure the top menu bar ---
        menubar = tk.Menu(self.window)
        self.window.config(menu=menubar)

        # Data Menu
        data_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Data", menu=data_menu)
        data_menu.add_command(label="Import Curves...", command=self.import_curves)
        data_menu.add_command(label="Export Curves...", command=self.export_curves)

        # Windows Menu
        windows_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Windows", menu=windows_menu)
        self.show_curve_manager = tk.BooleanVar(value=True)
        windows_menu.add_checkbutton(
            label="Curve Manager",
            variable=self.show_curve_manager,
            command=self.toggle_sidebar)
        windows_menu.add_separator()
        windows_menu.add_command(label="Quadrant System...", command=self.open_quadrant_system)

        # Settings Menu
        settings_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Settings", menu=settings_menu)

        # Exposure Mode submenu
        mode_menu = tk.Menu(settings_menu, tearoff=0)
        settings_menu.add_cascade(label="Exposure Input Mode", menu=mode_menu)
        mode_menu.add_radiobutton(
            label="Relative (Relative exposure steps)",
            variable=self.exposure_mode,
            value="relative",
            command=self.on_mode_change_event)
        mode_menu.add_radiobutton(
            label="Absolute (Actual lux-seconds)",
            variable=self.exposure_mode,
            value="absolute",
            command=self.on_mode_change_event)

        settings_menu.add_separator()

        self.plot_mode = tk.StringVar(value="linear_paper")
        settings_menu.add_radiobutton(
            label="Linear Paper (H&D)", variable=self.plot_mode,
            value="linear_paper", command=self.on_plot_mode_change)
        settings_menu.add_radiobutton(
            label="Double Log Paper", variable=self.plot_mode,
            value="log_paper", command=self.on_plot_mode_change)

        settings_menu.add_separator()
        settings_menu.add_checkbutton(
            label="Show Data Point Markers",
            variable=self.show_markers,
            command=self.redraw_plot)

        # --- Top controls for adding curves ---
        top_controls_frame = tk.Frame(self.window)
        top_controls_frame.pack(fill=tk.X, padx=10, pady=5)

        data_frame = tk.LabelFrame(top_controls_frame, text="New Curve Data", padx=10, pady=10)
        data_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Mode indicator label
        self.mode_indicator = tk.Label(data_frame, text="", font=("Helvetica", 9, "italic"), fg="blue")
        self.mode_indicator.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 5))

        self.x_label = tk.Label(data_frame, text="X-Axis Values:")
        self.x_label.grid(row=1, column=0, sticky="w")
        self.x_entry = tk.Entry(data_frame, width=50)
        self.x_entry.grid(row=2, column=0, pady=2, padx=5)

        self.y_label = tk.Label(data_frame, text="Y-Axis Values (Density):")
        self.y_label.grid(row=1, column=1, sticky="w", padx=10)
        self.y_entry = tk.Entry(data_frame, width=50)
        self.y_entry.grid(row=2, column=1, pady=2, padx=5)

        add_button = tk.Button(top_controls_frame, text="Add Curve", font=("Helvetica", 12, "bold"), command=self.add_curve)
        add_button.pack(side=tk.RIGHT, padx=10, ipady=10)

        # --- Main layout ---
        main_container = tk.Frame(self.window)
        main_container.pack(fill=tk.BOTH, expand=True)

        # Sidebar container
        self.sidebar_container = tk.Frame(main_container, relief=tk.SUNKEN, bd=2, width=350)
        self.sidebar_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)
        self.sidebar_container.pack_propagate(False)

        # Sidebar header
        sidebar_header = tk.Frame(self.sidebar_container, bg="#e0e0e0")
        sidebar_header.pack(fill=tk.X, pady=0)

        tk.Label(
            sidebar_header, text="Curve Manager",
            font=("Helvetica", 12, "bold"), bg="#e0e0e0"
        ).pack(side=tk.LEFT, padx=10, pady=5)

        # Tabbed interface for Film and Paper curves
        self.notebook = ttk.Notebook(self.sidebar_container)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Film curves tab
        film_tab = tk.Frame(self.notebook)
        self.notebook.add(film_tab, text="Film Curves")

        scroll_container_film = tk.Frame(film_tab)
        scroll_container_film.pack(fill=tk.BOTH, expand=True)

        self.scrollbar = tk.Scrollbar(scroll_container_film)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.canvas = tk.Canvas(scroll_container_film, highlightthickness=0, yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.scrollbar.config(command=self.canvas.yview)

        self.scrollable_frame = tk.Frame(self.canvas)
        self.canvas_frame = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")

        # Paper curves tab
        paper_tab = tk.Frame(self.notebook)
        self.notebook.add(paper_tab, text="Paper Curves")

        scroll_container_paper = tk.Frame(paper_tab)
        scroll_container_paper.pack(fill=tk.BOTH, expand=True)

        self.scrollbar_paper = tk.Scrollbar(scroll_container_paper)
        self.scrollbar_paper.pack(side=tk.RIGHT, fill=tk.Y)

        self.canvas_paper = tk.Canvas(scroll_container_paper, highlightthickness=0, yscrollcommand=self.scrollbar_paper.set)
        self.canvas_paper.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.scrollbar_paper.config(command=self.canvas_paper.yview)

        self.scrollable_frame_paper = tk.Frame(self.canvas_paper)
        self.canvas_frame_paper = self.canvas_paper.create_window((0, 0), window=self.scrollable_frame_paper, anchor="nw")

        # Bind events for film tab
        self.scrollable_frame.bind("<Configure>", self.on_frame_configure)
        self.canvas.bind("<Configure>", self.on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # Bind events for paper tab
        self.scrollable_frame_paper.bind("<Configure>", self.on_frame_configure_paper)
        self.canvas_paper.bind("<Configure>", self.on_canvas_configure_paper)

        # Floating button
        self.show_sidebar_button = tk.Button(
            main_container, text="»\n▼", command=self.toggle_sidebar,
            font=("Helvetica", 12, "bold"), width=3, height=2,
            relief=tk.RAISED, bg="#4a90d9", fg="white", cursor="hand2"
        )
        self.show_sidebar_button.place_forget()

        # Plot frame
        self.plot_frame = tk.Frame(main_container)
        self.plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots()
        self.canvas_widget = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas_widget.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Enable hover tooltips
        self.annotation = None
        self.canvas_widget.mpl_connect('motion_notify_event', self.on_hover)

        # Initialize UI state
        self.on_mode_change_event()  # Set up exposure mode UI
        self.on_plot_mode_change()   # Set up plot

    def on_mode_change_event(self):
        """Called when exposure input mode changes"""
        mode = self.exposure_mode.get()

        # Update input labels based on mode
        if mode == "absolute":
            self.x_label.config(text="X: Exposure (lux-seconds):")
            self.mode_indicator.config(text="Mode: Absolute - Enter actual exposure in lux-seconds")
            # Clear reference when switching to absolute
            self.reference_curve = None
            self.reference_iso_speed = None
        else:  # relative
            self.x_label.config(text="X: Relative Exposure Steps:")
            self.mode_indicator.config(text="Mode: Relative - Set a reference curve with box speed")

        # Update sample data
        self.update_sample_data()

        # Update all curve control frames to show/hide reference button
        for widget in self.scrollable_frame.winfo_children():
            if isinstance(widget, CurveControlFrame):
                widget.update_ref_button_visibility()
                widget.update_ref_indicator()

    def update_sample_data(self):
        """Update sample data in entry fields based on current mode"""
        mode = self.exposure_mode.get()
        self.x_entry.delete(0, tk.END)
        self.y_entry.delete(0, tk.END)

        if mode == "absolute":
            # Sample data with actual lux-seconds
            self.x_entry.insert(0, "0.01, 0.1, 1, 10, 100, 1000")
            self.y_entry.insert(0, "0.10, 0.15, 0.45, 1.25, 2.05, 2.45")
        else:  # relative
            # Sample data with relative steps
            self.x_entry.insert(0, "1, 2, 3, 4, 5, 6")
            self.y_entry.insert(0, "0.10, 0.15, 0.45, 1.25, 2.05, 2.45")

    def on_hover(self, event):
        """Show coordinates when hovering over plot"""
        if event.inaxes != self.ax:
            if self.annotation:
                self.annotation.set_visible(False)
                self.canvas_widget.draw_idle()
            return

        min_dist = float('inf')
        closest_point = None
        closest_curve = None

        for curve in self.curves:
            if len(curve["x"]) != len(curve["y"]):
                continue

            mode = self.plot_mode.get()
            if mode == 'log_paper':
                x_plot = [10**val for val in curve["x"]]
                y_plot = [10**val for val in curve["y"]]
            else:
                x_plot = curve["x"]
                y_plot = curve["y"]

            for i, (x, y) in enumerate(zip(x_plot, y_plot)):
                try:
                    x_disp, y_disp = self.ax.transData.transform((x, y))
                    dist = ((x_disp - event.x)**2 + (y_disp - event.y)**2)**0.5

                    if dist < min_dist and dist < 20:
                        min_dist = dist
                        closest_point = (x, y, curve["x"][i], curve["y"][i])
                        closest_curve = curve["name"]
                except:
                    pass

        if closest_point:
            x_plot, y_plot, x_orig, y_orig = closest_point

            if not self.annotation:
                self.annotation = self.ax.annotate(
                    '', xy=(0, 0), xytext=(15, 15),
                    textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.9),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0')
                )

            mode = self.plot_mode.get()
            if mode == 'log_paper':
                text = f"{closest_curve}\nExposure: {x_plot:.4f} lxs\nOpacity: {y_plot:.4f}"
            else:
                text = f"{closest_curve}\nLog H: {x_orig:.4f}\nDensity: {y_orig:.4f}"

            self.annotation.set_text(text)
            self.annotation.xy = (x_plot, y_plot)
            self.annotation.set_visible(True)
            self.canvas_widget.draw_idle()
        else:
            if self.annotation:
                self.annotation.set_visible(False)
                self.canvas_widget.draw_idle()

    def on_frame_configure(self, event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def on_canvas_configure(self, event):
        canvas_width = event.width
        self.canvas.itemconfig(self.canvas_frame, width=canvas_width)

    def update_scroll_region(self):
        self.scrollable_frame.update_idletasks()
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def on_frame_configure_paper(self, event=None):
        self.canvas_paper.configure(scrollregion=self.canvas_paper.bbox("all"))

    def on_canvas_configure_paper(self, event):
        canvas_width = event.width
        self.canvas_paper.itemconfig(self.canvas_frame_paper, width=canvas_width)

    def update_scroll_region_paper(self):
        self.scrollable_frame_paper.update_idletasks()
        self.canvas_paper.configure(scrollregion=self.canvas_paper.bbox("all"))

    def _on_mousewheel(self, event):
        if self.sidebar_visible and self.canvas.winfo_containing(event.x_root, event.y_root) == self.canvas:
            if event.delta > 0 or event.num == 4:
                self.canvas.yview_scroll(-1, "units")
            elif event.delta < 0 or event.num == 5:
                self.canvas.yview_scroll(1, "units")

    def toggle_sidebar(self):
        if self.show_curve_manager.get():
            self.sidebar_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, before=self.plot_frame)
            self.sidebar_visible = True
            self.show_sidebar_button.place_forget()
        else:
            self.sidebar_container.pack_forget()
            self.sidebar_visible = False
            self.show_sidebar_button.place(x=10, y=10)

    def open_quadrant_system(self):
        """Open the Quadrant System window"""
        QuadrantSystemWindow(self.window, self)

    def export_curves(self):
        if not self.curves:
            messagebox.showinfo("Export", "There are no curves to export.")
            return

        filepath = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
            title="Export Curves As..."
        )
        if not filepath:
            return

        try:
            with open(filepath, 'w') as f:
                for curve in self.curves:
                    f.write(f"[__{curve['name']}__]\n")
                    f.write(f"color = {curve['color']}\n")
                    f.write(f"linestyle = {curve.get('linestyle', 'solid')}\n")
                    f.write(f"x = {', '.join(map(str, curve['x']))}\n")
                    f.write(f"y = {', '.join(map(str, curve['y']))}\n\n")
            messagebox.showinfo("Export Successful", f"Successfully exported {len(self.curves)} curve(s).")
        except Exception as e:
            messagebox.showerror("Export Error", f"An error occurred: {e}")

    def import_curves(self):
        filepath = filedialog.askopenfilename(
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
            title="Import Curves From..."
        )
        if not filepath:
            return

        try:
            with open(filepath, 'r') as f:
                imported_curves = []
                current_curve = {}
                for line in f:
                    line = line.strip()
                    if line.startswith("[__") and line.endswith("__]"):
                        if current_curve:
                            imported_curves.append(current_curve)
                        current_curve = {"name": line[3:-3], "linestyle": "solid"}
                    elif line.startswith("color ="):
                        current_curve["color"] = line.split(" = ")[1]
                    elif line.startswith("linestyle ="):
                        current_curve["linestyle"] = line.split(" = ")[1]
                    elif line.startswith("x ="):
                        current_curve["x"] = [float(val) for val in line.split(" = ")[1].split(',')]
                    elif line.startswith("y ="):
                        current_curve["y"] = [float(val) for val in line.split(" = ")[1].split(',')]
                if current_curve:
                    imported_curves.append(current_curve)

            if not imported_curves:
                messagebox.showwarning("Import Warning", "No valid curve data found in the selected file.")
                return

            # Clear existing curves and UI
            for widget in self.scrollable_frame.winfo_children():
                widget.destroy()
            self.curves = []
            self.reference_curve = None
            self.reference_iso_speed = None

            # Load new curves
            self.curves = imported_curves
            self.next_curve_num = len(self.curves) + 1
            for curve in self.curves:
                CurveControlFrame(self.scrollable_frame, curve, self)

            self.redraw_plot()
            self.window.after(50, self.update_scroll_region)
            messagebox.showinfo("Import Successful", f"Successfully imported {len(self.curves)} curve(s).")

        except Exception as e:
            messagebox.showerror("Import Error", f"Could not parse the file. Ensure it is a valid curve file.\n\nDetails: {e}")

    def on_plot_mode_change(self):
        """Called when plot visualization mode changes (linear vs log-log)"""
        # Just redraw the plot - data entry is controlled by exposure_mode
        self.redraw_plot()

    def add_curve(self):
        try:
            x_input = [float(item.strip()) for item in self.x_entry.get().split(',')]
            y_input = [float(item.strip()) for item in self.y_entry.get().split(',')]
        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid, comma-separated numbers.")
            return
        if len(x_input) != len(y_input):
            messagebox.showerror("Data Mismatch", "The number of X and Y data points must be the same.")
            return

        exposure_mode = self.exposure_mode.get()
        x_data_log_h, y_data_density = [], []

        # Process X data based on exposure mode
        if exposure_mode == "absolute":
            # Absolute mode: X values are in lux-seconds, convert to log H
            if any(val <= 0 for val in x_input):
                messagebox.showerror("Input Error", "Exposure values must be > 0 in absolute mode.")
                return
            x_data_log_h = [math.log10(val) for val in x_input]
        else:  # relative
            # Relative mode: X values are relative exposure steps (unitless)
            # Just use as-is for log H scale
            x_data_log_h = x_input

        # Y data is always density
        y_data_density = y_input

        # Determine which tab is active (Film or Paper)
        current_tab = self.notebook.index(self.notebook.select())

        if current_tab == 0:  # Film tab
            new_curve = {
                "name": f"Film {self.next_curve_num}",
                "x": x_data_log_h,
                "y": y_data_density,
                "color": f"C{len(self.curves) % 10}",
                "linestyle": "solid",
                "exposure_mode": exposure_mode,
                "curve_type": "film"
            }
            self.curves.append(new_curve)
            self.next_curve_num += 1
            CurveControlFrame(self.scrollable_frame, new_curve, self)
            self.window.after(50, self.update_scroll_region)
        else:  # Paper tab
            new_curve = {
                "name": f"Paper {self.next_paper_num}",
                "x": x_data_log_h,
                "y": y_data_density,
                "color": f"C{len(self.paper_curves) % 10}",
                "linestyle": "solid",
                "curve_type": "paper"
            }
            self.paper_curves.append(new_curve)
            self.next_paper_num += 1
            PaperCurveControlFrame(self.scrollable_frame_paper, new_curve, self)
            self.window.after(50, self.update_scroll_region_paper)

        self.redraw_plot()

    def interpolate_log_h(self, densities, log_hs, target_density):
        """Interpolate to find log_H at a given density"""
        if not densities or not log_hs: return None
        for i in range(len(densities) - 1):
            d1, d2 = densities[i], densities[i + 1]
            if min(d1, d2) <= target_density <= max(d1, d2):
                h1, h2 = log_hs[i], log_hs[i + 1]
                if d2 == d1:
                    return h1
                t = (target_density - d1) / (d2 - d1)
                return h1 + t * (h2 - h1)
        return None

    def interpolate_density(self, log_hs, densities, target_log_h):
        """Interpolate to find density at a given log_H"""
        if not log_hs or not densities: return None
        for i in range(len(log_hs) - 1):
            h1, h2 = log_hs[i], log_hs[i + 1]
            if min(h1, h2) <= target_log_h <= max(h1, h2):
                d1, d2 = densities[i], densities[i + 1]
                if h2 == h1:
                    return d1
                t = (target_log_h - h1) / (h2 - h1)
                return d1 + t * (d2 - d1)
        return None

    def redraw_plot(self):
        self.ax.clear()
        mode = self.plot_mode.get()
        show_markers = self.show_markers.get()

        if mode == 'log_paper':
            self.ax.set_xscale('log')
            self.ax.set_yscale('log')
            self.ax.set_xlabel("Exposure (H) in lxs")
            self.ax.set_ylabel("Opacity (1/T)")
            self.ax.set_title("Double Logarithmic Plot")
            for curve in self.curves:
                x_to_plot = [10**val for val in curve["x"]]
                y_to_plot = [10**val for val in curve["y"]]
                if len(x_to_plot) == len(y_to_plot):
                    linestyle = self.linestyle_map.get(curve.get("linestyle", "solid"), '-')
                    marker = 'o' if show_markers else ''
                    self.ax.plot(x_to_plot, y_to_plot, marker=marker, linestyle=linestyle,
                                color=curve["color"], label=curve["name"], markersize=6)
        else:  # linear_paper
            self.ax.set_xscale('linear')
            self.ax.set_yscale('linear')
            self.ax.set_xlabel("Log Exposure (log H)")
            self.ax.set_ylabel("Density (D)")
            self.ax.set_title("Characteristic Curve (H&D)")
            for curve in self.curves:
                if len(curve["x"]) == len(curve["y"]):
                    linestyle = self.linestyle_map.get(curve.get("linestyle", "solid"), '-')
                    marker = 'o' if show_markers else ''
                    self.ax.plot(curve["x"], curve["y"], marker=marker, linestyle=linestyle,
                                color=curve["color"], label=curve["name"], markersize=6)

        self.ax.grid(True, which='both', linestyle='--')
        if self.curves:
            self.ax.legend()
        self.canvas_widget.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = SensitometricPlotter(root)
    root.mainloop()