"""Build the paper from published aggregate results (no input caches needed)."""

import csv
import json
import math
import re
import shutil
import subprocess
from collections import Counter
from datetime import date
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
BUILD = PAPER / "build"
METRICS = ("coef", "se", "p", "p_wild", "p_dk", "N", "n_countries")


def rows(name):
    with (ROOT / "results" / "tables" / f"{name}.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def compare(row, summary):
    for field, value in summary.items():
        if field not in row:
            continue
        if value is None:
            assert row[field] == "", (field, row)
        else:
            assert math.isclose(float(row[field]), value, rel_tol=1e-12, abs_tol=1e-14), (
                field, row, value
            )


def format_number(value, digits):
    return f"{float(value):,.{digits}f}"


def table(name, data, fields=METRICS):
    lines = []
    for label, record in data:
        cells = [str(label)]
        for field in fields:
            value = record.get(field)
            digits = 5 if field in ("coef", "se") else 0 if field in ("N", "n_countries") else 3
            cells.append("--" if value in (None, "") else format_number(value, digits))
        lines.append(" & ".join(cells) + r" \\")
    (BUILD / f"{name}.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")
    return lines


def plot(sets, name, xlabel):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), layout="constrained")
    for axis, (title, data, key, color, label) in zip(axes, sets, strict=True):
        x = [int(row[key]) for row in data]
        y = [float(row["coef"]) for row in data]
        e = [1.96 * float(row["se"]) for row in data]
        axis.axhline(0, color="0.4", lw=0.75)
        if name == "events":
            axis.axvline(-1, color="0.5", ls=":", lw=0.8)
        axis.errorbar(x, y, yerr=e, color=color, fmt="o", markersize=3, capsize=2)
        axis.set(xticks=x, xlabel=xlabel, ylabel=label, title=title)
        axis.spines[["right", "top"]].set_visible(False)
    fig.savefig(BUILD / f"{name}.pdf")
    plt.close(fig)


def main():
    BUILD.mkdir(exist_ok=True)
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    h = summary["headline"]
    sample = summary["sample"]
    models = {row["model"]: row for row in rows("headline_models")}
    forward = rows("m2_forward_lp")
    reverse = rows("m3_reverse_lp")
    event_rows = rows("event_study")
    iv = {row["model"]: row for row in rows("m4_first_stage_and_reduced_form")}
    robust = {(r["robustness"], r["model"]): r for r in rows("robustness")}
    for name, result in (
        ("M1", h["M1"]), ("M1_noinfl", h["M1_noinfl"]["with_VE"]),
        ("M1_noinfl_without_VE", h["M1_noinfl"]["without_VE"]), ("M4", h["M4"]),
    ):
        compare(models[name], result)
    for key, data in (("M2", forward), ("M3", reverse)):
        for row in data:
            horizon = row["horizon"]
            compare(row, h[key][horizon])
            compare(models[f"{key}_h{horizon}"], h[key][horizon])
    for row in event_rows:
        compare(row, h["M5"][row["event"]][row["relative_month"]])
    assert all(float(row[field]) > 0.05 for row in forward
               for field in ("p", "p_wild", "p_dk"))
    assert all(float(row["p_wild"]) >= 0.05 for row in event_rows
               if int(row["relative_month"]) < 0)
    compare(iv["M4 first stage"], h["M4"]["first_stage"])
    compare(iv["M4 reduced form"], h["M4"]["reduced_form"])
    assert sample["countries"] == len(config["sample"]["countries"])
    for key in ("fetch_start", "fetch_end", "estimation_start", "estimation_end"):
        assert sample[key] == config["sample"][key]

    def month(value):
        return date.fromisoformat(value + "-01").strftime("%B %Y")
    values = {
        "PanelCount": format_number(sample["panel_rows"], 0),
        "PanelCountries": str(sample["countries"]),
        "CpiCountries": str(h["M1"]["n_countries"]),
        "PanelStart": month(sample["fetch_start"]), "PanelEnd": month(sample["fetch_end"]),
        "EstimationStart": month(sample["estimation_start"]),
        "EstimationEnd": month(sample["estimation_end"]),
        "ExposureStart": month(config["trends"]["exposure_timeframe"].split()[0][:7]),
        "ExposureEnd": month(config["trends"]["exposure_timeframe"].split()[1][:7]),
        "IVF": format_number(h["M4"]["first_stage"]["cluster_robust_F"], 3),
        "BootstrapDraws": str(config["models"]["wild_bootstrap_reps"]),
        "TerraDate": month(config["models"]["events"]["Terra/LUNA"]),
        "FtxDate": month(config["models"]["events"]["FTX"]),
    }
    records = {
        "Main": h["M1"], "Forward": h["M2"]["0"], "Reverse": h["M3"]["1"],
        "First": h["M4"]["first_stage"], "Reduced": h["M4"]["reduced_form"],
        "Iv": h["M4"], "TerraPost": h["M5"]["Terra/LUNA"]["1"],
        "FtxPre": h["M5"]["FTX"]["-5"], "WithVe": h["M1_noinfl"]["with_VE"],
        "Official": robust["AR official FX", "M2_h0"],
        "Winsor": robust["Winsorized dep 1/99", "M1 winsorized dep"],
        "Binance": robust["Binance keyword", "M2_h0"],
        "BinanceLater": robust["Binance keyword", "M2_h3"],
    }
    for prefix, record in records.items():
        for suffix, field, digits in (
            ("Coef", "coef", 5), ("Cluster", "p", 3), ("Wild", "p_wild", 3),
            ("Dk", "p_dk", 3), ("Obs", "N", 0),
        ):
            if record.get(field) not in (None, ""):
                values[prefix + suffix] = format_number(record[field], digits)
    (BUILD / "numbers.tex").write_text("".join(
        rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in values.items()
    ))
    event_groups = {
        label: [row for row in event_rows if row["event"] == label]
        for label in config["models"]["events"]
    }
    tables = [
        table("headline", [(label, records[label]) for label in (
            "Main", "Forward", "Reverse", "First", "Reduced", "Iv"
        )]),
        table("sensitivity", [(label, record) for label, record in (
            ("Official Argentina FX (forward)", records["Official"]),
            ("Binance keyword (same month)", records["Binance"]),
            ("Binance keyword (three months)", records["BinanceLater"]),
            ("Winsorized FX change", records["Winsor"]),
            ("No inflation, with Venezuela", records["WithVe"]),
            ("No inflation, without Venezuela", h["M1_noinfl"]["without_VE"]),
        )], ("coef", "se", "p", "p_dk", "N")),
        table("forward", [(row["horizon"], row) for row in forward]),
        table("reverse", [(row["horizon"], row) for row in reverse]),
        *(table(filename, [(r["relative_month"], r) for r in event_groups[label]],
                ("coef", "se", "p", "p_wild", "N", "n_countries"))
          for filename, label in (("terra", "Terra/LUNA"), ("ftx", "FTX"))),
    ]
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    plot([("Search interest and FX", forward, "horizon", "#156c63", "FX log points"),
          ("FX and search interest", reverse, "horizon", "#a44835", "Log search index")],
         "projections", "Horizon (months)")
    event_colors = ("#156c63", "#a44835")
    plot([(label, data, "relative_month", color, "FX log points per exposure point")
          for (label, data), color in zip(event_groups.items(), event_colors, strict=True)],
         "events", "Month relative to event")
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-output-directory=build",
             "paper.tex"], cwd=PAPER, check=True,
        )

    # Check ordered numeric cells row by row in the appendix, and check the
    # occurrence counts of empirical macros in the rendered manuscript.
    from pypdf import PdfReader

    numeric = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
    expected = Counter()
    source = (PAPER / "paper.tex").read_text()
    for name, value in values.items():
        expected.update(numeric.findall(value) * len(re.findall(rf"\\{name}\b", source)))
    reader = PdfReader(BUILD / "paper.pdf")
    pages = [page.extract_text().replace("\N{MINUS SIGN}", "-") for page in reader.pages]
    expected_rows = [numeric.findall(line) for lines in tables for line in lines]
    appendix = "\n".join(pages[-3:])
    printed_rows = [numeric.findall(line) for line in appendix.splitlines()
                    if len(numeric.findall(line)) >= 5]
    assert printed_rows == expected_rows, "PDF appendix rows differ from the result tables"
    printed = Counter(numeric.findall(" ".join(pages)))
    for row in expected_rows:
        printed.subtract(row)
    missing = expected - printed
    assert not missing, f"PDF numeric cross-check failed: {dict(missing)}"
    shutil.copyfile(BUILD / "paper.pdf", PAPER / "paper.pdf")
    count = sum(expected.values()) + sum(map(len, expected_rows))
    print(f"PDF numeric cross-check: {count} printed values; 0 mismatches.")


if __name__ == "__main__":
    main()
