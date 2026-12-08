# USDT Search Interest and Currency Depreciation

**[Paper (PDF)](paper/paper.pdf)**

Does a change in USDT search interest tend to come before or after local-currency depreciation in emerging markets? This study examines **timing and association**, not whether stablecoin adoption causes depreciation. Google Trends measures relative search interest, not adoption, transaction volumes, or capital flows.

## Design and results

The monthly panel spans January 2019–June 2024 (1,980 country-months, 30 countries). The main estimation window starts in January 2020. The inflation-controlled models omit Venezuela because no CPI series is configured for it; models without inflation report results with and without Venezuela. Depreciation is 100 times the log change in local currency units per USD. The primary models use country and month fixed effects and lagged year-on-year inflation. In both directions, local projections use three monthly lags of depreciation and of changes in log search interest, with cumulative outcomes measured from the prior month. Horizon zero is contemporaneous.

| Model | Estimate | Country-clustered p | Wild-cluster p | Observations |
| --- | ---: | ---: | ---: | ---: |
| M1: USDT interest and same-month depreciation | 0.17279 | 0.392 | 0.412 | 1,566 |
| M2, horizon 0: change in USDT interest and same-month depreciation | 0.22914 | 0.603 | 0.672 | 1,566 |
| M3, horizon 1: depreciation and cumulative USDT interest change | 0.00425 | 0.038 | 0.100 | 1,537 |
| M4: shift-share reduced form | −0.00161 | 0.419 | 0.434 | 1,566 |

- **Forward:** no evidence that USDT interest leads depreciation at the tested horizons. This does not rule out an effect.
- **Reverse:** the positive one-month association is suggestive only. Its Driscoll–Kraay p-value is 0.111; it does not survive a 5% wild-cluster test, and the horizon tests are pointwise, not adjusted for multiple comparisons.
- **IV and events:** 2019 search exposure interacted with global monthly USDT supply growth gives a same-sample country-clustered first-stage Wald F of **6.645**. The first stage is not strong enough to support a causal reading, and the design does not establish that supply growth affects FX only through USDT interest. Terra/LUNA and FTX event studies compare FX movements by pre-period exposure; they do not identify event effects.

See the [result tables](results/tables/) and [audit](AUDIT.md) for inference and data caveats.

## Results at a glance

![Bidirectional local projections with country-clustered intervals](docs/figures/local-projections.png)

Search interest does not reliably lead depreciation. In the reverse direction, the one-month estimate is positive, but its wild-cluster p-value is 0.100. The two panels use different units and scales.

![Depreciation gradients by search exposure around Terra/LUNA and FTX](docs/figures/event-profiles.png)

The event profiles compare currencies by pre-event search exposure. The dotted line marks the omitted month immediately before each event; the profiles do not isolate causal effects.

![Country-month observations retained by local projection horizon](docs/figures/sample-by-horizon.png)

Both projections retain 29 countries at every horizon. Longer horizons need more future observations, so the sample falls from 1,566 to 1,392 country-months.

Run `make readme-figures` to regenerate these charts from the checked-in aggregate tables, without downloading source data.

## Reproduce locally

From the repository root, using Python 3.11:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
make test
make fetch
make build
make analysis
```

Tests use synthetic fixtures and do not need the data. The last three commands fetch inputs locally, build and validate the panel, then write tables under `results/` and figures under `results/figures/`. With previously fetched inputs, skip `make fetch` for an offline run. The committed output was regenerated from the archived local input vintage; a fresh download may be incomplete or differ, particularly for Google Trends. The archived inputs themselves are not distributed. See [data sources and reuse](data/README.md) for what is excluded and why.

To rebuild the paper from the checked-in tables without fetching any data, install pdfLaTeX and its standard LaTeX packages, install the paper-only PDF checker with `.venv/bin/python -m pip install pypdf`, and run `.venv/bin/python paper/build.py`. This regenerates the figures and tables, checks printed results, and writes `paper/paper.pdf`.

Code and repository documentation: [MIT](LICENSE). Third-party data are subject to their respective terms.
