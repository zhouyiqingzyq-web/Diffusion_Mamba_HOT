"""Plot saved OPE curves; never rerun the tracker or alter predictions."""
import json
from pathlib import Path


def plot_evaluation(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    result = json.loads((directory / "metrics.json").read_text())
    out = directory / "result_plots"
    out.mkdir(exist_ok=True)
    curves = [("success", "success_thresholds", "success_curve", "IoU threshold", "Success rate"),
              ("precision", "precision_thresholds", "precision_curve", "Center error (pixels)", "Precision")]
    for name, xkey, ykey, xlabel, ylabel in curves:
        fig, ax = plt.subplots(figsize=(6, 4))
        main = result["metrics"]
        ax.plot(main[xkey], main[ykey], label="All validation", linewidth=2)
        for domain, values in sorted(result["domains"].items()):
            ax.plot(values[xkey], values[ykey], label=domain)
        ax.set(xlabel=xlabel, ylabel=ylabel, ylim=(0, 1.01))
        ax.grid(alpha=.25)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(out / f"{name}_plot.pdf")
        fig.savefig(out / f"{name}_plot.png", dpi=300)
        plt.close(fig)
