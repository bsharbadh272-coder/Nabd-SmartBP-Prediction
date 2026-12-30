"""Smart Blood Pressure Prediction - Tkinter GUI."""
import tkinter as tk
from tkinter import messagebox, ttk, filedialog
import csv, sqlite3, datetime
from pathlib import Path
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import model as ml

BG, CARD, GOLD, TXT = "#0b132b", "#1c2541", "#d4af37", "#f5f5f5"
FIELDS = [  # key, label, default, min, max
    ("age", "العمر (سنة)", 45, 18, 80), ("bmi", "مؤشر كتلة الجسم", 26, 18, 40),
    ("heart_rate", "نبض القلب", 75, 55, 110), ("sleep", "ساعات النوم", 7, 3, 10),
    ("salt", "الملح (غرام/يوم)", 8, 2, 15), ("activity", "النشاط (دقيقة/يوم)", 30, 0, 120),
    ("stress", "التوتر (1-10)", 5, 1, 10), ("sbp", "الضغط الانقباضي الحالي", 125, 80, 200),
    ("dbp", "الضغط الانبساطي الحالي", 82, 50, 130)]

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Smart Blood Pressure Prediction")
        self.geometry("1100x720"); self.configure(bg=BG)
        self.model, best, scores = ml.train()
        self.best, self.scores = best, scores
        self.db = sqlite3.connect(Path(__file__).with_name("history.db"))
        self.db.execute("CREATE TABLE IF NOT EXISTS history(date TEXT, name TEXT, sbp REAL, dbp REAL, pred_sbp REAL, pred_dbp REAL, status TEXT)")
        tk.Label(self, text="التنبؤ الذكي بتغيرات ضغط الدم", font=("Segoe UI", 24, "bold"),
                 bg=BG, fg=GOLD).pack(pady=12)
        st = ttk.Style(self); st.theme_use("clam")
        st.configure("TNotebook", background=BG)
        st.configure("TNotebook.Tab", font=("Segoe UI", 13, "bold"), padding=(20, 6), background=CARD, foreground=TXT)
        st.map("TNotebook.Tab", background=[("selected", GOLD)], foreground=[("selected", BG)])
        st.configure("Treeview", rowheight=28, font=("Segoe UI", 11))
        self.footer = tk.Label(self, font=("Segoe UI", 11), bg=BG, fg=GOLD)
        self.footer.pack(side="bottom", pady=8)
        tabs = ttk.Notebook(self); tabs.pack(fill="both", expand=True, padx=16)
        body, hist, stats = (tk.Frame(tabs, bg=BG) for _ in range(3))
        for f, n in ((body, "التنبؤ"), (hist, "السجل"), (stats, "تحليل النماذج")): tabs.add(f, text=n)
        form = tk.Frame(body, bg=CARD, padx=16, pady=12); form.pack(side="right", fill="y")
        self.entries = {}
        for i, (key, label, default, *_) in enumerate(FIELDS):
            tk.Label(form, text=label, font=("Segoe UI", 13), bg=CARD, fg=TXT).grid(row=i, column=1, sticky="e", pady=6, padx=8)
            e = tk.Entry(form, width=8, font=("Segoe UI", 13), justify="center")
            e.insert(0, default); e.grid(row=i, column=0); self.entries[key] = e
        tk.Button(form, text="تنبّأ الآن", command=self.run, font=("Segoe UI", 15, "bold"),
                  bg=GOLD, fg=BG, cursor="hand2").grid(row=len(FIELDS), columnspan=2, sticky="ew", pady=14)
        out = tk.Frame(body, bg=BG); out.pack(side="left", fill="both", expand=True, padx=(0, 16))
        self.result = tk.Label(out, text="أدخل بياناتك ثم اضغط تنبّأ", font=("Segoe UI", 22, "bold"), bg=CARD, fg=TXT, pady=18)
        self.result.pack(fill="x")
        self.status = tk.Label(out, text="", font=("Segoe UI", 15), bg=BG, fg=TXT); self.status.pack(pady=8)
        self.fig = Figure(figsize=(6, 4), facecolor=CARD)
        self.canvas = FigureCanvasTkAgg(self.fig, out); self.canvas.get_tk_widget().pack(fill="both", expand=True)
        tk.Label(form, text="اسم المريض", font=("Segoe UI", 13), bg=CARD, fg=GOLD).grid(row=10, column=1, sticky="e")
        self.name = tk.Entry(form, width=14, justify="center"); self.name.grid(row=10, column=0)
        cols = ("date", "name", "sbp", "dbp", "pred_sbp", "pred_dbp", "status")
        self.tree = ttk.Treeview(hist, columns=cols, show="headings")
        for c, t in zip(cols, ("التاريخ", "الاسم", "SBP", "DBP", "المتوقع SBP", "المتوقع DBP", "الحالة")):
            self.tree.heading(c, text=t); self.tree.column(c, width=120, anchor="center")
        self.tree.pack(fill="both", expand=True, pady=10)
        self.button(hist, "تصدير CSV", self.export).pack(pady=6)
        self.button(stats, "تدريب على بيانات حقيقية (CSV)", self.load).pack(pady=8)
        self.afig = Figure(figsize=(10, 4), facecolor=CARD, layout="constrained")
        self.acanvas = FigureCanvasTkAgg(self.afig, stats); self.acanvas.get_tk_widget().pack(fill="both", expand=True)
        self.source = "بيانات اصطناعية"
        self.analyze(); self.refresh()

    def button(self, parent, text, command):
        return tk.Button(parent, text=text, command=command, font=("Segoe UI", 13, "bold"), bg=GOLD, fg=BG, padx=16)

    def analyze(self):
        self.footer.config(text=f"النموذج: {self.best} | متوسط الخطأ: {self.scores[self.best][0]:.1f} mmHg | {self.source} - ليس أداة تشخيص طبي")
        self.afig.clear(); a, b = self.afig.subplots(1, 2)
        a.bar([n.replace(" ", "\n") for n in self.scores], [v[0] for v in self.scores.values()], color=GOLD)
        a.set_title("MAE (lower is better)", color=TXT)
        m = self.model
        if hasattr(m, "coef_"):
            imp = abs(m.coef_).mean(axis=0); title = "Mean |coefficient| (depends on units)"
        elif hasattr(m, "feature_importances_"):
            imp = m.feature_importances_; title = "Feature importance"
        else:
            imp = sum(e.feature_importances_ for e in m.estimators_) / 2; title = "Feature importance"
        b.barh(ml.FEATURES, imp, color="#5bc0be"); b.set_title(title, color=TXT)
        for ax in (a, b): ax.set_facecolor(CARD); ax.tick_params(colors=TXT)
        self.acanvas.draw()

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if not path: return
        try:
            self.model, self.best, self.scores = ml.train(ml.load_csv(path))
        except Exception as e:
            return messagebox.showerror("خطأ في الملف", str(e))
        self.source = f"ملف: {Path(path).name}"
        self.analyze()

    def rows(self):
        return self.db.execute("SELECT * FROM history ORDER BY date DESC").fetchall()

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        for r in self.rows(): self.tree.insert("", "end", values=r)

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv")
        if not path: return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(self.tree["columns"]); w.writerows(self.rows())

    def run(self):
        values = {}
        for key, label, _, lo, hi in FIELDS:
            try:
                v = float(self.entries[key].get())
                if not lo <= v <= hi: raise ValueError
            except ValueError:
                return messagebox.showerror("خطأ", f"{label}: أدخل رقماً بين {lo} و {hi}")
            values[key] = v
        if values["dbp"] >= values["sbp"]:
            return messagebox.showerror("خطأ", "الانبساطي يجب أن يكون أقل من الانقباضي")
        s, d = ml.predict(self.model, values)
        text, color = ml.category(s, d)
        self.result.config(text=f"{s:.0f} / {d:.0f} mmHg", fg=color)
        self.status.config(text=f"{text}  |  التغير: {s-values['sbp']:+.0f} / {d-values['dbp']:+.0f}", fg=color)
        self.fig.clear(); ax = self.fig.add_subplot(111); ax.set_facecolor(CARD)
        x = [0, 1]
        ax.bar([i-.2 for i in x], [values["sbp"], values["dbp"]], .4, label="Current", color="#5bc0be")
        ax.bar([i+.2 for i in x], [s, d], .4, label="Predicted", color=GOLD)
        ax.set_xticks(x, ["Systolic", "Diastolic"]); ax.tick_params(colors=TXT); ax.legend()
        self.canvas.draw()
        self.db.execute("INSERT INTO history VALUES (?,?,?,?,?,?,?)",
            (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), self.name.get().strip() or "-",
             values["sbp"], values["dbp"], round(float(s)), round(float(d)), text))
        self.db.commit(); self.refresh()

if __name__ == "__main__":
    App().mainloop()
