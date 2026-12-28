# F1 Telemetry & Season Analysis Dashboard

> **Project Status (Sunset / Maintenance Mode):** Feature-complete as of `v1.0.0`, covering the 2025 and full 2026 Formula 1 seasons (all 23 completed 2026 championship rounds, R1–R23). Dependencies in `requirements.txt` are pinned to verified working versions for reproducibility.

A Streamlit dashboard for Formula 1 season standings, car-adjusted Driver Elo ratings, race strategy, and session telemetry analysis, powered by the [OpenF1 API](https://openf1.org) with optional [FastF1](https://docs.fastf1.dev/) support.

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Features

- **Season Overview** — Full 2025/2026 race calendar with Pole, P1/P2/P3, and Sprint winners, WDC/WCC standings, wins breakdown, points progression charts, and CSV export
- **Driver Elo** — Joint two-pass car-adjusted Driver Elo & Car Elo rating system (`elo.py`) with `Race + Qualifying`, `Race Only`, and `Qualifying Only` modes, optional DNF toggle, teammate H2H, Driver vs. Car scatter plot, round-by-round progression charts, and CSV export
- **Session Browser** — Select season (2025/2026), Grand Prix (plus optional Pre-Season Testing), and session type (FP1–3, Sprint, Qualifying, Race)
- **Driver Comparison** — Pick up to 5 drivers side-by-side
- **Lap Times & Sector Analysis** — Lap time evolution with tyre markers, grouped & stacked S1/S2/S3 breakdown, lap-by-lap Sector Delta, and sortable Lap Table
- **Track Telemetry & Corner Analysis** — Speed, throttle, brake, RPM, gear, DRS, time delta, spatial track dominance, and automated curvature-based corner apex analysis (FastF1 with OpenF1 fallback)
- **Race Position, Tyre Strategy & Team Radio** — Lap-by-lap position chart, compound stint timeline, and session team radio clips

## Data

OpenF1 is free for historical data (no API key needed). Rate limit: 3 req/s, 30 req/min.
Data is cached locally per session to avoid redundant requests. FastF1 caches to `.fastf1_cache/` when credentials are configured.
