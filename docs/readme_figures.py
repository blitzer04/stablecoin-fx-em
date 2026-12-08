"""Render README charts from the checked-in aggregate tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
INK = "#182b42"
MUTED = "#4b5d72"
TEAL = "#007c74"
RUST = "#ad4c2d"
GRID = "#e2e9ef"


def read(name):
    with (ROOT / "results" / "tables" / f"{name}.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def canvas(kicker, title, subtitle, panels=2):
    fig, axes = plt.subplots(1, panels, figsize=(9.6, 4.3), squeeze=False)
    fig.subplots_adjust(left=0.095, right=0.96, bottom=0.23, top=0.68, wspace=0.35)
    fig.text(.065, .93, kicker, color=TEAL, weight="bold", fontsize=10)
    fig.text(.065, .84, title, color=INK, weight="bold", fontsize=19)
    fig.text(.065, .765, subtitle, color=MUTED, fontsize=10.5)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, colors=MUTED)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    return fig, axes[0]


def intervals(ax, data, x_field, title, ylabel, color):
    x = [int(r[x_field]) for r in data]
    y = [float(r["coef"]) for r in data]
    error = [1.96 * float(r["se"]) for r in data]
    ax.axhline(0, color=MUTED, linewidth=.8)
    ax.errorbar(x, y, yerr=error, color=color, fmt="o", lw=1.4, capsize=3, markersize=5)
    ax.set_title(title, loc="left", pad=9, color=INK, weight="bold", fontsize=11)
    ax.set_ylabel(ylabel, color=MUTED)


def save(fig, filename, source):
    fig.text(.065, .06, source, color=MUTED, fontsize=8.5)
    fig.savefig(OUT / filename, dpi=240, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    forward = read("m2_forward_lp")
    reverse = read("m3_reverse_lp")
    fig, axes = canvas(
        "01 / LEAD–LAG PATTERNS",
        "No evidence search interest leads depreciation",
        "A positive reverse estimate at one month is sensitive to the inference method.",
    )
    intervals(axes[0], forward, "horizon", "Search interest → exchange rate", "FX log points", TEAL)
    intervals(axes[1], reverse, "horizon", "Depreciation → search interest",
              "Log search index", RUST)
    for ax in axes:
        ax.set(xticks=range(7), xlabel="Horizon (months)")
    save(fig, "local-projections.png",
         "Source: M2 and M3 model tables  |  Bars: pointwise 95% normal-reference intervals.")

    event = read("event_study")
    fig, axes = canvas(
        "02 / EVENT PROFILES",
        "Event profiles do not isolate an exchange-rate effect",
        "Currencies compared by pre-period USDT search exposure.",
    )
    for ax, name, color in zip(axes, ("Terra/LUNA", "FTX"), (TEAL, RUST), strict=True):
        intervals(ax, [r for r in event if r["event"] == name], "relative_month", name,
                  "FX log points per exposure point", color)
        ax.axvline(-1, color=MUTED, ls=":", lw=1.1)
        ax.set(xticks=range(-6, 7), xlabel="Months from event")
    save(fig, "event-profiles.png",
         "Source: M5 event study table  |  Bars: pointwise 95% normal-reference intervals.")

    sample = [(int(r["horizon"]), int(r["N"]), int(r["n_countries"])) for r in forward]
    assert sample == [
        (int(r["horizon"]), int(r["N"]), int(r["n_countries"])) for r in reverse
    ]
    x, counts, countries = zip(*sample, strict=True)
    assert len(set(countries)) == 1
    fig, (ax,) = canvas(
        "03 / ESTIMATION SAMPLE",
        "Longer horizons use fewer country-months",
        f"Both directions retain {countries[0]} countries at every horizon.",
        panels=1,
    )
    ax.plot(x, counts, color=TEAL, marker="o", lw=2.3, markersize=5)
    ax.margins(y=.25)
    for horizon, count in ((x[0], counts[0]), (x[-1], counts[-1])):
        ax.annotate(f"{count:,}", (horizon, count), xytext=(0, 10), textcoords="offset points",
                    ha="center", color=TEAL, weight="bold")
    ax.set(xticks=x, xlabel="Horizon (months)", ylabel="Country-months")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    save(fig, "sample-by-horizon.png",
         "Source: M2 and M3 model tables  |  Horizon zero uses same-month outcomes.")


if __name__ == "__main__":
    main()
