"""Tkinter GUI: choose target + algorithm, set parameters, run, view and save results."""
import tkinter as tk
from tkinter import ttk, messagebox

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from algorithms import pipelines

ALGOS = ["Decision Tree", "KNN", "KNN - find best k", "Compare both"]


class App(tk.Tk):
    def __init__(self, data, results_dir):
        super().__init__()
        self.title("Sports Store Analysis - Decision Tree & KNN")
        self.geometry("1250x700")
        self.data, self.results_dir = data, results_dir
        self.fig = self.report = self.canvas = None

        side = ttk.Frame(self, padding=10)
        side.pack(side="left", fill="y")
        ttk.Label(side, text=f"Products loaded: {len(data['price'])}").pack(anchor="w")

        self.target = tk.StringVar(value=pipelines.TARGETS[0])
        self.algo = tk.StringVar(value=ALGOS[0])
        self.depth = tk.IntVar(value=4)
        self.k = tk.IntVar(value=5)
        fields = [
            ("What to predict", ttk.Combobox(side, textvariable=self.target, width=26,
                                             values=pipelines.TARGETS, state="readonly")),
            ("Algorithm", ttk.Combobox(side, textvariable=self.algo, width=26,
                                       values=ALGOS, state="readonly")),
            ("Tree max depth (Decision Tree)", ttk.Spinbox(side, from_=1, to=10,
                                                           textvariable=self.depth, width=8)),
            ("k neighbors (KNN)", ttk.Spinbox(side, from_=1, to=50,
                                              textvariable=self.k, width=8)),
        ]
        for label, widget in fields:
            ttk.Label(side, text=label).pack(anchor="w", pady=(10, 0))
            widget.pack(anchor="w")

        ttk.Button(side, text="Run", command=self.run).pack(fill="x", pady=(20, 4))
        ttk.Button(side, text="Save to results/", command=self.save).pack(fill="x")

        box = ttk.Frame(side)
        box.pack(pady=10, fill="both", expand=True)
        self.log = tk.Text(box, width=50, height=18, font=("Courier", 8), wrap="none")
        sy = ttk.Scrollbar(box, orient="vertical", command=self.log.yview)
        sx = ttk.Scrollbar(box, orient="horizontal", command=self.log.xview)
        self.log.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.pack(side="right", fill="y"); sx.pack(side="bottom", fill="x")
        self.log.pack(side="left", fill="both", expand=True)

        self.plot_frame = ttk.Frame(self)
        self.plot_frame.pack(side="right", fill="both", expand=True)

    def run(self):
        t, a = self.target.get(), self.algo.get()
        try:
            if a == "Decision Tree":
                self.fig, self.report = pipelines.run_tree(self.data, t, self.depth.get())
            elif a == "KNN":
                self.fig, self.report = pipelines.run_knn(self.data, t, self.k.get())
            elif a == "KNN - find best k":
                self.fig, self.report = pipelines.run_best_k(self.data, t)
            else:
                self.fig, self.report = pipelines.run_compare(
                    self.data, t, self.depth.get(), self.k.get())
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.log.delete("1.0", "end")
        self.log.insert("end", self.report)

    def save(self):
        if self.fig is None:
            messagebox.showinfo("Nothing to save", "Run an algorithm first.")
            return
        name = {"Decision Tree": "tree", "KNN": "knn",
                "KNN - find best k": "knn_best_k", "Compare both": "compare"}[self.algo.get()]
        name += "_" + self.target.get().lower().replace(" ", "_")
        pipelines.save_result(name, self.fig, self.report, self.results_dir)
        messagebox.showinfo("Saved", f"Saved {name}.png and {name}.txt in results/")


def launch(data, results_dir):
    App(data, results_dir).mainloop()
