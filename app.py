# ============================================
# COMPLETE POWER QUALITY CLASSIFICATION GUI
# Supports: CSV Upload, Numerical Input, Drawing, Templates
# Fixed & Improved Version
# ============================================

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import threading
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ── Optional heavy imports ──────────────────────────────────────────────────
try:
    import joblib
    JOBLIB_OK = True
except ImportError:
    JOBLIB_OK = False

try:
    from tensorflow.keras.models import load_model  # type: ignore
    TF_OK = True
except ImportError:
    TF_OK = False


# ============================================================
class PowerQualityClassifierGUI:
    """
    Power Quality Classification System
    Input methods: CSV Upload · Numerical Entry · Interactive Drawing · Real-Time Monitor
    """

    CLASS_NAMES = ['Harmonic', 'Normal', 'Sag', 'Swell', 'Transient']
    CLASS_COLORS = {
        'Harmonic':  '#6A994E',
        'Normal':    '#2E86AB',
        'Sag':       '#A23B72',
        'Swell':     '#F18F01',
        'Transient': '#C73E1D',
    }

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Power Quality Classification System — LSTM Classifier")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')

        # ── State ──────────────────────────────────────────
        self.current_waveform: np.ndarray | None = None
        self.monitoring_active = False
        self.test_waveforms: np.ndarray | None = None
        self.test_labels = None
        self.test_index = 0
        self.csv_filename: str | None = None
        self.monitor_data = None
        self.monitor_index = 0
        self.history_data: list[dict] = []

        # Drawing scratch state
        self._drawing_active = False
        self._drawing_pts: list[tuple[float, float]] = []

        # Result / probability widget registries (filled by create_results_panel)
        self.result_labels: dict = {}
        self.prob_bars_dict: dict = {}

        # ── Bootstrap ──────────────────────────────────────
        self._load_models()
        self._build_ui()
        self.update_status("Ready.  Select an input method from the tabs above.")

    # ------------------------------------------------------------------ models
    def _load_models(self) -> None:
        """Load LSTM model + preprocessing artefacts with graceful fallbacks."""
        self.model = None
        if TF_OK:
            try:
                self.model = load_model('best_lstm_model.keras')
                print("✓ LSTM model loaded")
            except Exception as exc:
                print(f"⚠ LSTM model not found ({exc}). Using dummy predictions.")

        # Label encoder
        from sklearn.preprocessing import LabelEncoder  # type: ignore
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.CLASS_NAMES)
        if JOBLIB_OK:
            try:
                saved_le = joblib.load('label_encoder_pq.pkl')
                self.label_encoder = saved_le
                print("✓ Label encoder loaded")
            except Exception:
                print("⚠ Using default label encoder")

        # Normalization params
        self.X_min, self.X_max = -1.5, 1.5
        if JOBLIB_OK:
            try:
                self.X_min, self.X_max = joblib.load('normalization_params_pq.pkl')
                print("✓ Normalization parameters loaded")
            except Exception:
                print("⚠ Using default normalization range [−1.5, 1.5]")

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        # Status bar first so it stays at the very bottom
        self._create_status_bar()
        # Notebook fills the rest
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self._create_csv_tab()
        self._create_numerical_tab()
        self._create_drawing_tab()
        self._create_monitoring_tab()
        self._create_results_tab()

    # ================================================================ TAB 1 – CSV
    def _create_csv_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="📁 CSV Upload")

        left = ttk.Frame(tab)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        # File row
        ff = ttk.LabelFrame(left, text="File Selection", padding="10")
        ff.pack(fill=tk.X, pady=5)
        ttk.Button(ff, text="📂 Load CSV File", command=self._load_csv_file).pack(side=tk.LEFT, padx=5)
        ttk.Button(ff, text="🔄 Reload", command=self._reload_csv).pack(side=tk.LEFT, padx=5)
        self.csv_file_label = ttk.Label(ff, text="No file loaded", foreground='gray')
        self.csv_file_label.pack(side=tk.LEFT, padx=10)

        # Navigation row
        nf = ttk.LabelFrame(left, text="Navigation", padding="10")
        nf.pack(fill=tk.X, pady=5)
        ttk.Button(nf, text="◀ Previous",       command=self._prev_waveform).pack(side=tk.LEFT, padx=5)
        ttk.Button(nf, text="Next ▶",           command=self._next_waveform).pack(side=tk.LEFT, padx=5)
        ttk.Button(nf, text="🔍 Classify",       command=self._classify_current_csv).pack(side=tk.LEFT, padx=5)
        ttk.Button(nf, text="📊 Classify All",   command=self._classify_all_csv_threaded).pack(side=tk.LEFT, padx=5)
        self.waveform_counter = ttk.Label(nf, text="Waveform: 0 / 0")
        self.waveform_counter.pack(side=tk.RIGHT, padx=10)

        # Waveform canvas
        df = ttk.LabelFrame(left, text="Waveform Display", padding="10")
        df.pack(fill=tk.BOTH, expand=True, pady=5)
        self.csv_fig = Figure(figsize=(7, 4), dpi=100)
        self.csv_ax  = self.csv_fig.add_subplot(111)
        self._style_ax(self.csv_ax, "Waveform")
        self.csv_canvas = FigureCanvasTkAgg(self.csv_fig, master=df)
        self.csv_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._create_results_panel(tab, "csv")

    def _load_csv_file(self) -> None:
        filename = filedialog.askopenfilename(
            title="Select CSV File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not filename:
            return
        try:
            df = pd.read_csv(filename)
            # Accept columns named Col0…Col127, 0…127, or any 128 numeric cols
            wave_cols = [c for c in df.columns if str(c).lstrip('-').isdigit() or str(c).startswith('Col')]
            if len(wave_cols) < 128:
                # Fallback: take first 128 numeric columns
                wave_cols = df.select_dtypes(include=[np.number]).columns[:128].tolist()
            if len(wave_cols) < 128:
                messagebox.showerror("Error",
                    f"Found only {len(wave_cols)} numeric columns. Need at least 128.")
                return

            self.test_waveforms = df[wave_cols[:128]].values.astype(float)
            self.test_labels    = df['output'].values if 'output' in df.columns else None
            self.test_index     = 0
            self.csv_filename   = filename
            self.csv_file_label.config(text=filename.split('/')[-1], foreground='green')
            self._display_csv_waveform()
            self._update_csv_counter()
            self.update_status(f"Loaded {len(self.test_waveforms)} waveforms from {filename.split('/')[-1]}")
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to load file:\n{exc}")

    def _reload_csv(self) -> None:
        """Re-read the same file that was previously loaded."""
        if not self.csv_filename:
            messagebox.showinfo("No file", "Load a CSV file first.")
            return
        try:
            df = pd.read_csv(self.csv_filename)
            wave_cols = [c for c in df.columns if str(c).lstrip('-').isdigit() or str(c).startswith('Col')]
            if len(wave_cols) < 128:
                wave_cols = df.select_dtypes(include=[np.number]).columns[:128].tolist()
            self.test_waveforms = df[wave_cols[:128]].values.astype(float)
            self.test_labels    = df['output'].values if 'output' in df.columns else None
            self.test_index     = 0
            self._display_csv_waveform()
            self._update_csv_counter()
            self.update_status("File reloaded.")
        except Exception as exc:
            messagebox.showerror("Error", f"Reload failed:\n{exc}")

    def _display_csv_waveform(self, color: str = 'steelblue', title: str | None = None) -> None:
        if self.test_waveforms is None:
            return
        waveform = self.test_waveforms[self.test_index]
        self.current_waveform = waveform
        display = self._normalize(waveform)
        ax = self.csv_ax
        ax.clear()
        ax.plot(display, color=color, linewidth=1.5)
        ax.fill_between(range(128), display, 0, alpha=0.15, color=color)
        lbl = title or f"Waveform {self.test_index + 1} of {len(self.test_waveforms)}"
        if self.test_labels is not None:
            lbl += f"  [True: {self.test_labels[self.test_index]}]"
        self._style_ax(ax, lbl)
        self.csv_canvas.draw()

    def _prev_waveform(self) -> None:
        if self.test_waveforms is not None and self.test_index > 0:
            self.test_index -= 1
            self._display_csv_waveform()
            self._update_csv_counter()

    def _next_waveform(self) -> None:
        if self.test_waveforms is not None and self.test_index < len(self.test_waveforms) - 1:
            self.test_index += 1
            self._display_csv_waveform()
            self._update_csv_counter()

    def _update_csv_counter(self) -> None:
        n = len(self.test_waveforms) if self.test_waveforms is not None else 0
        self.waveform_counter.config(text=f"Waveform: {self.test_index + 1} / {n}")

    def _classify_current_csv(self) -> None:
        if self.current_waveform is None:
            messagebox.showwarning("No Data", "Load a CSV file first.")
            return
        pred, conf, probs = self._classify_waveform(self.current_waveform)
        self._update_results_display(pred, conf, probs, "csv")
        self._add_to_history(pred, conf, "CSV Upload")
        color = self.CLASS_COLORS.get(pred, 'steelblue')
        self._display_csv_waveform(color=color, title=f"Result: {pred} ({conf*100:.1f}%)")
        self.update_status(f"Classified as {pred} with {conf*100:.1f}% confidence")

    def _classify_all_csv_threaded(self) -> None:
        if self.test_waveforms is None:
            messagebox.showwarning("No Data", "Load a CSV file first.")
            return
        threading.Thread(target=self._classify_all_csv_worker, daemon=True).start()

    def _classify_all_csv_worker(self) -> None:
        results = []
        n = len(self.test_waveforms)
        for i, waveform in enumerate(self.test_waveforms):
            pred, conf, _ = self._classify_waveform(waveform)
            results.append({'Index': i + 1, 'Predicted Class': pred, 'Confidence': f"{conf*100:.1f}%"})
            self.root.after(0, self.update_status, f"Classifying… {i+1}/{n}")

        def _save():
            filename = filedialog.asksaveasfilename(
                title="Save Classification Results",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv")]
            )
            if filename:
                pd.DataFrame(results).to_csv(filename, index=False)
                messagebox.showinfo("Saved", f"Results saved to {filename}")
            self.update_status(f"Classify-all complete — {n} waveforms processed.")

        self.root.after(0, _save)

    # ============================================================ TAB 2 – NUMERICAL
    def _create_numerical_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="🔢 Numerical Input")

        left = ttk.Frame(tab)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        instr = ttk.LabelFrame(left, text="Instructions", padding="10")
        instr.pack(fill=tk.X, pady=5)
        ttk.Label(instr, text="Enter exactly 128 values — comma-separated, space-separated, or one per line.").pack()

        inp = ttk.LabelFrame(left, text="Waveform Values (128 numbers)", padding="10")
        inp.pack(fill=tk.BOTH, expand=True, pady=5)
        self.num_text = tk.Text(inp, height=12, font=('Courier', 9))
        scroll = ttk.Scrollbar(inp, command=self.num_text.yview)
        self.num_text.configure(yscrollcommand=scroll.set)
        self.num_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._load_sine_template(self.num_text)

        btn = ttk.Frame(left)
        btn.pack(fill=tk.X, pady=5)
        ttk.Button(btn, text="Clear",           command=self._clear_numerical).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn, text="Parse & Classify",command=self._classify_numerical).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn, text="Load Sine",       command=lambda: self._load_template('sine')).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn, text="Load Sag",        command=lambda: self._load_template('sag')).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn, text="Load Swell",      command=lambda: self._load_template('swell')).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn, text="Load Transient",  command=lambda: self._load_template('transient')).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn, text="Load Harmonic",   command=lambda: self._load_template('harmonic')).pack(side=tk.LEFT, padx=5)

        prev = ttk.LabelFrame(left, text="Waveform Preview", padding="10")
        prev.pack(fill=tk.BOTH, expand=True, pady=5)
        self.num_fig = Figure(figsize=(6, 3), dpi=100)
        self.num_ax  = self.num_fig.add_subplot(111)
        self._style_ax(self.num_ax, "Preview")
        self.num_canvas = FigureCanvasTkAgg(self.num_fig, master=prev)
        self.num_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._create_results_panel(tab, "num")

    def _load_sine_template(self, widget: tk.Text) -> None:
        wave = self._make_waveform('sine')
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, ', '.join(f"{v:.6f}" for v in wave))

    def _load_template(self, kind: str) -> None:
        wave = self._make_waveform(kind)
        self.num_text.delete("1.0", tk.END)
        self.num_text.insert(tk.END, ', '.join(f"{v:.6f}" for v in wave))
        self._draw_on_ax(self.num_ax, self.num_canvas, wave, title=f"Template: {kind.capitalize()}")

    def _clear_numerical(self) -> None:
        self.num_text.delete("1.0", tk.END)
        self.num_ax.clear()
        self._style_ax(self.num_ax, "Preview")
        self.num_canvas.draw()

    def _parse_numerical_input(self) -> np.ndarray:
        text = self.num_text.get("1.0", tk.END).strip()
        raw  = text.replace('\n', ',').replace(';', ',').split(',')
        nums = []
        for v in raw:
            v = v.strip()
            if v:
                try:
                    nums.append(float(v))
                except ValueError:
                    pass
        if len(nums) != 128:
            raise ValueError(f"Expected 128 values — got {len(nums)}.")
        return np.array(nums, dtype=float)

    def _classify_numerical(self) -> None:
        try:
            waveform = self._parse_numerical_input()
        except ValueError as exc:
            messagebox.showerror("Parse Error", str(exc))
            return
        self.current_waveform = waveform
        pred, conf, probs = self._classify_waveform(waveform)
        color = self.CLASS_COLORS.get(pred, 'steelblue')
        self._draw_on_ax(self.num_ax, self.num_canvas, waveform,
                         title=f"Result: {pred} ({conf*100:.1f}%)", color=color)
        self._update_results_display(pred, conf, probs, "num")
        self._add_to_history(pred, conf, "Numerical Input")
        self.update_status(f"Classified as {pred} with {conf*100:.1f}% confidence")

    # ============================================================ TAB 3 – DRAWING
    def _create_drawing_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="✏️ Draw Waveform")

        left = ttk.Frame(tab)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        df = ttk.LabelFrame(left, text="Click and drag to draw a waveform", padding="10")
        df.pack(fill=tk.BOTH, expand=True, pady=5)

        self.draw_fig = Figure(figsize=(7, 5), dpi=100)
        self.draw_ax  = self.draw_fig.add_subplot(111)
        self._reset_draw_ax()
        self.draw_canvas = FigureCanvasTkAgg(self.draw_fig, master=df)
        self.draw_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Mouse events — use canvas-level binding for speed
        self.draw_canvas.mpl_connect('button_press_event',  self._on_draw_press)
        self.draw_canvas.mpl_connect('button_release_event',self._on_draw_release)
        self.draw_canvas.mpl_connect('motion_notify_event', self._on_draw_motion)

        ctrl = ttk.Frame(df)
        ctrl.pack(fill=tk.X, pady=8)
        ttk.Button(ctrl, text="Clear",            command=self._clear_drawing).pack(side=tk.LEFT, padx=5)
        ttk.Button(ctrl, text="Classify Drawing", command=self._classify_drawing).pack(side=tk.LEFT, padx=5)
        for kind in ('sine', 'sag', 'swell', 'transient', 'harmonic'):
            ttk.Button(ctrl, text=f"Gen {kind.capitalize()}",
                       command=lambda k=kind: self._generate_drawing(k)).pack(side=tk.LEFT, padx=3)

        self._create_results_panel(tab, "draw")

        # Keep a live line artist for efficient redraw
        self._draw_line, = self.draw_ax.plot([], [], 'steelblue', linewidth=2)

    def _reset_draw_ax(self) -> None:
        self.draw_ax.clear()
        self.draw_ax.set_title("Draw your waveform (click and drag)")
        self.draw_ax.set_xlabel("Sample (1 to 128)")
        self.draw_ax.set_ylabel("Amplitude (−1.5 to 1.5)")
        self.draw_ax.set_xlim(0, 128)
        self.draw_ax.set_ylim(-1.5, 1.5)
        self.draw_ax.grid(True, alpha=0.3)
        self.draw_ax.axhline(y=0, color='black', linewidth=0.5)

    def _on_draw_press(self, event) -> None:
        if event.inaxes == self.draw_ax:
            self._drawing_active = True
            self._drawing_pts = [(event.xdata, event.ydata)]

    def _on_draw_release(self, event) -> None:
        self._drawing_active = False
        if len(self._drawing_pts) >= 2:
            self._finalize_drawing()

    def _on_draw_motion(self, event) -> None:
        if not self._drawing_active or event.inaxes != self.draw_ax:
            return
        x = float(np.clip(event.xdata, 0, 128))
        y = float(np.clip(event.ydata, -1.5, 1.5))
        self._drawing_pts.append((x, y))
        # Efficient live update — only redraw the line, not the full figure
        xs = [p[0] for p in self._drawing_pts]
        ys = [p[1] for p in self._drawing_pts]
        self._draw_line.set_data(xs, ys)
        self.draw_canvas.draw_idle()

    def _finalize_drawing(self) -> None:
        xs = np.array([p[0] for p in self._drawing_pts])
        ys = np.array([p[1] for p in self._drawing_pts])
        # Sort by x so interpolation is monotone
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        x_grid = np.linspace(0, 128, 128)
        self.current_waveform = np.interp(x_grid, xs, ys)
        self._redraw_draw_canvas(self.current_waveform, 'steelblue', "Drawn waveform (128 pts)")

    def _redraw_draw_canvas(self, wave, color='steelblue', title="Waveform") -> None:
        self._reset_draw_ax()
        self.draw_ax.plot(wave, color=color, linewidth=2)
        self.draw_ax.fill_between(range(128), wave, 0, alpha=0.15, color=color)
        self.draw_ax.set_title(title)
        # Re-attach live line on top
        self._draw_line, = self.draw_ax.plot([], [], color, linewidth=2)
        self.draw_canvas.draw()

    def _clear_drawing(self) -> None:
        self._drawing_pts = []
        self.current_waveform = None
        self._reset_draw_ax()
        self._draw_line, = self.draw_ax.plot([], [], 'steelblue', linewidth=2)
        self.draw_canvas.draw()
        self._clear_results_display("draw")

    def _classify_drawing(self) -> None:
        if self.current_waveform is None:
            messagebox.showwarning("No Waveform", "Draw a waveform first.")
            return
        pred, conf, probs = self._classify_waveform(self.current_waveform)
        color = self.CLASS_COLORS.get(pred, 'steelblue')
        self._redraw_draw_canvas(self.current_waveform, color, f"Result: {pred} ({conf*100:.1f}%)")
        self._update_results_display(pred, conf, probs, "draw")
        self._add_to_history(pred, conf, "Drawing")
        self.update_status(f"Classified as {pred} with {conf*100:.1f}% confidence")

    def _generate_drawing(self, kind: str) -> None:
        wave = self._make_waveform(kind)
        self.current_waveform = wave
        color = {'sine': 'green', 'sag': 'purple', 'swell': 'orange',
                 'transient': 'red', 'harmonic': '#6A994E'}.get(kind, 'steelblue')
        self._redraw_draw_canvas(wave, color, f"Generated: {kind.capitalize()}")

    # ============================================================ TAB 4 – MONITOR
    def _create_monitoring_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="⏺ Real-Time Monitor")

        left = ttk.Frame(tab)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        ctrl = ttk.LabelFrame(left, text="Monitoring Controls", padding="10")
        ctrl.pack(fill=tk.X, pady=5)

        ttk.Label(ctrl, text="Data Source:").pack(side=tk.LEFT, padx=5)
        self.monitor_source = ttk.Combobox(ctrl, values=["CSV File", "Simulated Generator"], width=22, state='readonly')
        self.monitor_source.pack(side=tk.LEFT, padx=5)
        self.monitor_source.current(1)

        ttk.Label(ctrl, text="Interval (ms):").pack(side=tk.LEFT, padx=5)
        self.monitor_interval = ttk.Spinbox(ctrl, from_=100, to=5000, increment=100, width=8)
        self.monitor_interval.pack(side=tk.LEFT, padx=5)
        self.monitor_interval.set(500)

        self.monitor_btn = ttk.Button(ctrl, text="▶ Start Monitoring", command=self._toggle_monitoring)
        self.monitor_btn.pack(side=tk.LEFT, padx=15)
        self.monitor_status_lbl = ttk.Label(ctrl, text="● Stopped", foreground='red')
        self.monitor_status_lbl.pack(side=tk.LEFT, padx=5)

        disp = ttk.LabelFrame(left, text="Live Waveform", padding="10")
        disp.pack(fill=tk.BOTH, expand=True, pady=5)
        self.monitor_fig = Figure(figsize=(8, 4), dpi=100)
        self.monitor_ax  = self.monitor_fig.add_subplot(111)
        self._style_ax(self.monitor_ax, "Monitoring — waiting to start")
        self.monitor_canvas = FigureCanvasTkAgg(self.monitor_fig, master=disp)
        self.monitor_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Mini history table inside monitor tab
        hist = ttk.LabelFrame(left, text="Recent Predictions", padding="10")
        hist.pack(fill=tk.X, pady=5)
        cols = ('Time', 'Class', 'Confidence')
        self.monitor_tree = ttk.Treeview(hist, columns=cols, show='headings', height=6)
        for c in cols:
            self.monitor_tree.heading(c, text=c)
            self.monitor_tree.column(c, width=100)
        sb = ttk.Scrollbar(hist, orient=tk.VERTICAL, command=self.monitor_tree.yview)
        self.monitor_tree.configure(yscrollcommand=sb.set)
        self.monitor_tree.pack(side=tk.LEFT, fill=tk.X, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        self._create_results_panel(tab, "monitor")

    def _toggle_monitoring(self) -> None:
        if self.monitoring_active:
            self._stop_monitoring()
        else:
            self._start_monitoring()

    def _start_monitoring(self) -> None:
        source = self.monitor_source.get()
        if source == "CSV File":
            if self.test_waveforms is None:
                messagebox.showwarning("No Data", "Load a CSV file in the CSV Upload tab first.")
                return
            self.monitor_data  = self.test_waveforms
            self.monitor_index = 0
        else:
            self.monitor_data = "simulated"

        self.monitoring_active = True
        self.monitor_btn.config(text="⏹ Stop Monitoring")
        self.monitor_status_lbl.config(text="● Running", foreground='green')
        threading.Thread(target=self._monitor_loop, daemon=True).start()

    def _stop_monitoring(self) -> None:
        self.monitoring_active = False
        self.monitor_btn.config(text="▶ Start Monitoring")
        self.monitor_status_lbl.config(text="● Stopped", foreground='red')

    def _monitor_loop(self) -> None:
        interval = max(0.1, int(self.monitor_interval.get()) / 1000.0)
        while self.monitoring_active:
            if self.monitor_data == "simulated":
                # Randomly pick a waveform type to simulate variety
                import random
                kind = random.choice(['sine', 'sag', 'swell', 'transient', 'harmonic'])
                noise = np.random.normal(0, 0.05, 128)
                waveform = self._make_waveform(kind) + noise
            else:
                # CSV source
                if self.monitor_index >= len(self.monitor_data):
                    self.root.after(0, self._stop_monitoring)
                    break
                waveform = self.monitor_data[self.monitor_index]
                self.monitor_index += 1

            pred, conf, probs = self._classify_waveform(waveform)
            self.root.after(0, self._update_monitor_display, waveform, pred, conf, probs)
            time.sleep(interval)

    def _update_monitor_display(self, waveform, pred, conf, probs) -> None:
        color = self.CLASS_COLORS.get(pred, 'steelblue')
        display = self._normalize(waveform)
        ax = self.monitor_ax
        ax.clear()
        ax.plot(display, color=color, linewidth=1.5)
        ax.fill_between(range(128), display, 0, alpha=0.15, color=color)
        self._style_ax(ax, f"Result: {pred} ({conf*100:.1f}%)")
        self.monitor_canvas.draw()
        self._update_results_display(pred, conf, probs, "monitor")

        ts = datetime.now().strftime("%H:%M:%S")
        self.monitor_tree.insert("", 0, values=(ts, pred, f"{conf*100:.1f}%"))
        # Keep table bounded
        children = self.monitor_tree.get_children()
        if len(children) > 30:
            self.monitor_tree.delete(children[-1])
        self.update_status(f"Monitor: {pred} ({conf*100:.1f}%)")

    # ============================================================ TAB 5 – HISTORY
    def _create_results_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="📊 Results & History")

        stats_f = ttk.LabelFrame(tab, text="Classification Statistics", padding="10")
        stats_f.pack(fill=tk.X, padx=5, pady=5)
        self.stats_text = tk.Text(stats_f, height=9, font=('Courier', 10), state='disabled')
        self.stats_text.pack(fill=tk.X)
        ttk.Button(stats_f, text="🔄 Refresh Statistics", command=self._refresh_statistics).pack(pady=5)

        hist_f = ttk.LabelFrame(tab, text="Classification History", padding="10")
        hist_f.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        cols = ('Timestamp', 'Source', 'Class', 'Confidence')
        self.history_tree = ttk.Treeview(hist_f, columns=cols, show='headings', height=15)
        for c, w in zip(cols, [160, 130, 100, 90]):
            self.history_tree.heading(c, text=c)
            self.history_tree.column(c, width=w)
        sb = ttk.Scrollbar(hist_f, orient=tk.VERTICAL, command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=sb.set)
        self.history_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        exp = ttk.Frame(tab)
        exp.pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(exp, text="📎 Export History to CSV", command=self._export_history).pack(side=tk.LEFT, padx=5)
        ttk.Button(exp, text="🗑 Clear History",         command=self._clear_history).pack(side=tk.LEFT, padx=5)

    def _add_to_history(self, pred: str, conf: float, source: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.history_tree.insert("", 0, values=(ts, source, pred, f"{conf*100:.1f}%"))
        self.history_data.append({'Timestamp': ts, 'Source': source,
                                  'Predicted Class': pred, 'Confidence': conf})
        children = self.history_tree.get_children()
        if len(children) > 200:
            self.history_tree.delete(children[-1])

    def _refresh_statistics(self) -> None:
        self.stats_text.configure(state='normal')
        self.stats_text.delete("1.0", tk.END)
        if not self.history_data:
            self.stats_text.insert(tk.END, "No classification history yet.")
            self.stats_text.configure(state='disabled')
            return
        df = pd.DataFrame(self.history_data)
        lines = ["=" * 50, "CLASSIFICATION STATISTICS", "=" * 50, ""]
        lines.append(f"Total classifications : {len(df)}")
        lines.append("")
        lines.append("Class distribution:")
        for cls in self.CLASS_NAMES:
            n   = (df['Predicted Class'] == cls).sum()
            pct = n / len(df) * 100
            lines.append(f"  {cls:<12}: {n:>4}  ({pct:.1f}%)")
        lines.append("")
        lines.append("By input source:")
        for src in df['Source'].unique():
            lines.append(f"  {src}: {(df['Source'] == src).sum()}")
        self.stats_text.insert(tk.END, "\n".join(lines))
        self.stats_text.configure(state='disabled')

    def _export_history(self) -> None:
        if not self.history_data:
            messagebox.showwarning("No Data", "No history to export.")
            return
        fn = filedialog.asksaveasfilename(
            title="Save History", defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")])
        if fn:
            pd.DataFrame(self.history_data).to_csv(fn, index=False)
            messagebox.showinfo("Saved", f"History exported to {fn}")

    def _clear_history(self) -> None:
        if messagebox.askyesno("Confirm", "Clear all classification history?"):
            for item in self.history_tree.get_children():
                self.history_tree.delete(item)
            self.history_data.clear()
            self.stats_text.configure(state='normal')
            self.stats_text.delete("1.0", tk.END)
            self.stats_text.insert(tk.END, "History cleared.")
            self.stats_text.configure(state='disabled')

    # ============================================================ SHARED HELPERS
    def _create_results_panel(self, parent, tab_id: str) -> None:
        """Right-side results panel with prediction label + probability bars."""
        right = ttk.Frame(parent, width=220)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)
        right.pack_propagate(False)

        rf = ttk.LabelFrame(right, text="Classification Result", padding="10")
        rf.pack(fill=tk.X, pady=5)
        lbl = ttk.Label(rf, text="Not classified yet", font=('Arial', 13, 'bold'),
                        justify='center', wraplength=190)
        lbl.pack(pady=8)
        conf_lbl = ttk.Label(rf, text="", font=('Arial', 10))
        conf_lbl.pack()
        self.result_labels[tab_id] = {'label': lbl, 'confidence': conf_lbl}

        pf = ttk.LabelFrame(right, text="Class Probabilities", padding="10")
        pf.pack(fill=tk.X, pady=5)
        bars, labels = {}, {}
        for cls in self.CLASS_NAMES:
            row = ttk.Frame(pf)
            row.pack(fill=tk.X, pady=2)
            ttk.Label(row, text=f"{cls}:", width=10, anchor='w').pack(side=tk.LEFT)
            bar = ttk.Progressbar(row, length=120, mode='determinate', maximum=100)
            bar.pack(side=tk.LEFT, padx=4)
            pct_lbl = ttk.Label(row, text="0.0%", width=6)
            pct_lbl.pack(side=tk.LEFT)
            bars[cls]   = bar
            labels[cls] = pct_lbl
        self.prob_bars_dict[tab_id] = {'bars': bars, 'labels': labels}

    def _update_results_display(self, pred: str, conf: float, probs: np.ndarray, tab_id: str) -> None:
        if tab_id in self.result_labels:
            color = self.CLASS_COLORS.get(pred, 'green')
            self.result_labels[tab_id]['label'].config(text=pred.upper(), foreground=color)
            self.result_labels[tab_id]['confidence'].config(text=f"Confidence: {conf*100:.1f}%")
        if tab_id in self.prob_bars_dict:
            for i, cls in enumerate(self.CLASS_NAMES):
                pct = float(probs[i]) * 100 if i < len(probs) else 0.0
                self.prob_bars_dict[tab_id]['bars'][cls]['value']  = pct
                self.prob_bars_dict[tab_id]['labels'][cls].config(text=f"{pct:.1f}%")

    def _clear_results_display(self, tab_id: str) -> None:
        if tab_id in self.result_labels:
            self.result_labels[tab_id]['label'].config(text="Not classified yet", foreground='black')
            self.result_labels[tab_id]['confidence'].config(text="")
        if tab_id in self.prob_bars_dict:
            for cls in self.CLASS_NAMES:
                self.prob_bars_dict[tab_id]['bars'][cls]['value'] = 0
                self.prob_bars_dict[tab_id]['labels'][cls].config(text="0.0%")

    def _classify_waveform(self, waveform: np.ndarray) -> tuple[str, float, np.ndarray]:
        """Classify a 128-point waveform. Returns (class_name, confidence, probabilities)."""
        if self.model is None:
            # Deterministic dummy based on simple heuristics so demos make sense
            rms   = float(np.sqrt(np.mean(waveform ** 2)))
            peaks = float(np.max(np.abs(waveform)))
            t     = np.linspace(0, 2 * np.pi, 128)
            ref   = np.sin(t)
            corr  = float(np.corrcoef(waveform, ref)[0, 1]) if np.std(waveform) > 1e-6 else 0
            if   corr > 0.90:    pred_idx = 1   # Normal
            elif peaks > 1.3:    pred_idx = 3   # Swell
            elif rms < 0.4:      pred_idx = 2   # Sag
            elif peaks > 1.0:    pred_idx = 4   # Transient
            else:                pred_idx = 0   # Harmonic
            probs = np.zeros(len(self.CLASS_NAMES))
            probs[pred_idx] = 0.85
            probs += np.random.uniform(0, 0.05, len(self.CLASS_NAMES))
            probs /= probs.sum()
            pred_idx = int(np.argmax(probs))
            return self.CLASS_NAMES[pred_idx], float(probs[pred_idx]), probs

        norm = np.clip(self._normalize(waveform), 0, 1).reshape(1, 128, 1)
        probs = self.model.predict(norm, verbose=0)[0]
        idx   = int(np.argmax(probs))
        return self.label_encoder.classes_[idx], float(probs[idx]), probs

    # ──────────────────────────────────────── utility
    def _normalize(self, waveform: np.ndarray) -> np.ndarray:
        span = self.X_max - self.X_min
        return (waveform - self.X_min) / (span if span != 0 else 1)

    @staticmethod
    def _style_ax(ax, title: str = "") -> None:
        ax.set_title(title)
        ax.set_xlabel("Sample (1 to 128)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 128)

    def _draw_on_ax(self, ax, canvas, wave: np.ndarray,
                    title: str = "", color: str = 'steelblue') -> None:
        display = self._normalize(wave)
        ax.clear()
        ax.plot(display, color=color, linewidth=1.5)
        ax.fill_between(range(128), display, 0, alpha=0.15, color=color)
        self._style_ax(ax, title)
        canvas.draw()

    @staticmethod
    def _make_waveform(kind: str) -> np.ndarray:
        """Generate a canonical synthetic waveform for a given disturbance type."""
        t = np.linspace(0, 2 * np.pi, 128)
        base = np.sin(t)
        if kind == 'sine':
            return base
        if kind == 'sag':
            w = base.copy()
            w[(t > 1) & (t < 5)] *= 0.4
            return w
        if kind == 'swell':
            w = base.copy()
            w[(t > 1) & (t < 5)] *= 1.5
            return w
        if kind == 'transient':
            w = base.copy()
            idx = 64
            w[idx:idx+8] += np.array([1.2, 1.5, 1.8, 1.4, 1.0, 0.7, 0.4, 0.2])
            return w
        if kind == 'harmonic':
            return base + 0.3 * np.sin(3 * t) + 0.15 * np.sin(5 * t)
        return base

    # ──────────────────────────────────────── status bar
    def _create_status_bar(self) -> None:
        self._status_var = tk.StringVar(value="Ready")
        ttk.Label(self.root, textvariable=self._status_var,
                  relief=tk.SUNKEN, anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)

    def update_status(self, msg: str) -> None:
        self._status_var.set(msg)
        self.root.update_idletasks()


# ============================================================
def main() -> None:
    root = tk.Tk()
    PowerQualityClassifierGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()