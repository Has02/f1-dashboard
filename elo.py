"""
elo.py — Car-adjusted F1 Driver & Constructor Elo rating engine.

Separates driver skill (Driver Elo) from machinery (Car Elo) using a two-pass
joint additive Bradley-Terry / Elo model:

  Combined package rating:  S_i = R_i + (C_{team(i)} - 1500)

Pass 1 estimates each constructor's opening car strength so early rounds do not
leak raw car pace into Driver Elo. Pass 2 then initializes every driver at 1500
and runs chronologically across every classified session (Race, Qualifying,
Sprint), decomposing each driver's pairwise residual into:
  - Team mean residual -> updates Car Elo (captures car pace & upgrades)
  - Teammate-relative residual + car-adjusted grid residual -> updates Driver Elo

Because teammate matchups cancel Car Elo identically, drivers who consistently
beat their teammate and finish ahead of what their car's Elo predicts gain the
most Driver Elo, irrespective of whether they drive a front-runner or backmarker.
"""

from collections import defaultdict
import pandas as pd

BASE_ELO = 1500.0
K_DRIVER = 52.0
K_CAR_PASS1 = 90.0
K_CAR_PASS2 = 48.0
GRID_SHARE = 0.35  # 35% car-adjusted grid residual, 65% teammate-relative residual

SESSION_WEIGHT_MODES = {
    "Race + Qualifying": {
        "Sprint Qualifying": 0.20,
        "Sprint": 0.35,
        "Qualifying": 0.50,
        "Race": 1.00,
    },
    "Race Only": {
        "Sprint": 0.35,
        "Race": 1.00,
    },
    "Qualifying Only": {
        "Sprint Qualifying": 0.35,
        "Qualifying": 1.00,
    },
}

_SESSION_ORDER = {
    "Sprint Qualifying": 0,
    "Sprint": 1,
    "Qualifying": 2,
    "Race": 3,
}


def _expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def _is_true(val) -> bool:
    if isinstance(val, bool):
        return val
    if pd.isna(val):
        return False
    return str(val).strip().lower() in ("true", "1", "yes")


def _run_elo_pass(
    ordered_meetings: pd.DataFrame,
    sessions_by_mk: dict,
    results_by_sk: dict,
    sess_drv_info: dict,
    latest_drv_info: dict,
    team_colors: dict,
    weights: dict,
    include_dnfs: bool,
    init_car: dict | None = None,
    k_driver: float = K_DRIVER,
    k_car: float = K_CAR_PASS2,
    record_history: bool = False,
) -> dict:
    driver_elo = defaultdict(lambda: BASE_ELO)
    car_elo = defaultdict(lambda: BASE_ELO)
    if init_car:
        for tname, val in init_car.items():
            car_elo[tname] = val

    driver_peak = defaultdict(lambda: BASE_ELO)
    driver_sessions = defaultdict(int)
    driver_races = defaultdict(int)
    driver_pos_vs_car = defaultdict(list)
    race_h2h_wins = defaultdict(int)
    race_h2h_losses = defaultdict(int)
    qual_h2h_wins = defaultdict(int)
    qual_h2h_losses = defaultdict(int)
    driver_latest_team = {}
    seen_drivers = set()
    seen_teams = set()
    early_car_snapshot = {}

    driver_history_rows = []
    car_history_rows = []
    early_cutoff = min(6, len(ordered_meetings))

    for _, mrow in ordered_meetings.iterrows():
        mk = int(mrow["meeting_key"])
        rnum = int(mrow.get("round_num", 0))
        rlabel = f"R{rnum}"
        m_sessions = sorted(sessions_by_mk.get(mk, []), key=lambda x: x[0])

        round_had_update = False
        for _, sk, sname in m_sessions:
            sdf = results_by_sk.get(sk)
            if sdf is None or sdf.empty:
                continue
            w = weights.get(sname, 0.0)
            if w == 0.0 and not (record_history and sname in ("Race", "Qualifying")):
                continue

            classified = []
            dnfs = []
            for _, r in sdf.iterrows():
                if pd.isna(r.get("driver_number")):
                    continue
                dnum = int(r["driver_number"])
                if _is_true(r.get("dns")) or _is_true(r.get("dsq")):
                    continue
                info = sess_drv_info.get((sk, dnum)) or latest_drv_info.get(dnum)
                if not info or not info.get("team_name"):
                    continue
                tname = info["team_name"]
                driver_latest_team[dnum] = tname

                pos_val = pd.to_numeric(r.get("position"), errors="coerce")
                is_qual_session = sname in ("Qualifying", "Sprint Qualifying")
                is_dnf = pd.isna(pos_val) if is_qual_session else (_is_true(r.get("dnf")) or pd.isna(pos_val))
                laps_done = pd.to_numeric(r.get("number_of_laps"), errors="coerce")
                laps_done = float(laps_done) if pd.notna(laps_done) else 0.0

                if not is_dnf:
                    classified.append({
                        "driver_number": dnum,
                        "team": tname,
                        "rank_key": (0, float(pos_val)),
                        "pos": float(pos_val),
                    })
                elif include_dnfs:
                    dnfs.append({
                        "driver_number": dnum,
                        "team": tname,
                        "rank_key": (1, -laps_done),
                        "pos": None,
                    })

            participants = classified + dnfs
            n = len(participants)
            if n < 2:
                continue

            pre_drv = {p["driver_number"]: driver_elo[p["driver_number"]] for p in participants}
            pre_car = {p["team"]: car_elo[p["team"]] for p in participants}

            if record_history and sname == "Race" and len(classified) >= 2:
                for p in participants:
                    driver_races[p["driver_number"]] += 1
                for i, pi in enumerate(classified):
                    di = pi["driver_number"]
                    ti = pi["team"]
                    exp_pos = 1.0 + sum(
                        1.0 - _expected_score(pre_car[ti], pre_car[pj["team"]])
                        for j, pj in enumerate(classified) if i != j
                    )
                    cls_rank = 1.0 + sum(
                        1.0 if pj["pos"] < pi["pos"] else (0.5 if pj["pos"] == pi["pos"] else 0.0)
                        for j, pj in enumerate(classified) if i != j
                    )
                    driver_pos_vs_car[di].append(exp_pos - cls_rank)

            if record_history and sname in ("Race", "Qualifying"):
                cls_by_team = defaultdict(list)
                for p in classified:
                    cls_by_team[p["team"]].append(p)
                for t_members in cls_by_team.values():
                    if len(t_members) == 2:
                        a, b = t_members[0], t_members[1]
                        if a["pos"] < b["pos"]:
                            winner, loser = a["driver_number"], b["driver_number"]
                        elif b["pos"] < a["pos"]:
                            winner, loser = b["driver_number"], a["driver_number"]
                        else:
                            continue
                        if sname == "Race":
                            race_h2h_wins[winner] += 1
                            race_h2h_losses[loser] += 1
                        else:
                            qual_h2h_wins[winner] += 1
                            qual_h2h_losses[loser] += 1

            if w <= 0.0:
                continue

            round_had_update = True
            combined = {
                p["driver_number"]: pre_drv[p["driver_number"]] + (pre_car[p["team"]] - BASE_ELO)
                for p in participants
            }

            residuals = {}
            for i, pi in enumerate(participants):
                di = pi["driver_number"]
                si = combined[di]
                r_sum = 0.0
                for j, pj in enumerate(participants):
                    if i == j:
                        continue
                    dj = pj["driver_number"]
                    if pi["rank_key"] < pj["rank_key"]:
                        actual = 1.0
                    elif pi["rank_key"] > pj["rank_key"]:
                        actual = 0.0
                    else:
                        actual = 0.5
                    r_sum += actual - _expected_score(si, combined[dj])
                residuals[di] = r_sum / (n - 1)

            by_team = defaultdict(list)
            for p in participants:
                by_team[p["team"]].append(p)

            for tname, t_members in by_team.items():
                seen_teams.add(tname)
                team_mean_res = sum(residuals[p["driver_number"]] for p in t_members) / len(t_members)
                car_damp = 1.0 if len(t_members) >= 2 else 0.5
                car_elo[tname] += w * k_car * car_damp * team_mean_res

                for p in t_members:
                    dnum = p["driver_number"]
                    seen_drivers.add(dnum)
                    tm_rel = residuals[dnum] - team_mean_res if len(t_members) >= 2 else 0.0
                    drv_delta = w * k_driver * (GRID_SHARE * residuals[dnum] + (1.0 - GRID_SHARE) * tm_rel)
                    driver_elo[dnum] += drv_delta
                    if driver_elo[dnum] > driver_peak[dnum]:
                        driver_peak[dnum] = driver_elo[dnum]
                    driver_sessions[dnum] += 1

        if rnum == early_cutoff:
            early_car_snapshot = dict(car_elo)

        if record_history and round_had_update:
            for dnum in sorted(seen_drivers):
                info = latest_drv_info.get(dnum, {})
                tname = driver_latest_team.get(dnum, info.get("team_name", ""))
                driver_history_rows.append({
                    "round_num": rnum,
                    "round_label": rlabel,
                    "driver_number": dnum,
                    "acronym": info.get("acronym", str(dnum)),
                    "team_name": tname,
                    "team_colour": team_colors.get(tname, info.get("team_colour", "#FFFFFF")),
                    "driver_elo": round(driver_elo[dnum], 1),
                    "car_elo": round(car_elo[tname], 1) if tname else BASE_ELO,
                })
            for tname in sorted(seen_teams):
                car_history_rows.append({
                    "round_num": rnum,
                    "round_label": rlabel,
                    "team_name": tname,
                    "team_colour": team_colors.get(tname, "#FFFFFF"),
                    "car_elo": round(car_elo[tname], 1),
                })

    return {
        "driver_elo": driver_elo,
        "car_elo": car_elo,
        "early_car": early_car_snapshot or dict(car_elo),
        "driver_peak": driver_peak,
        "driver_sessions": driver_sessions,
        "driver_races": driver_races,
        "driver_pos_vs_car": driver_pos_vs_car,
        "race_h2h_wins": race_h2h_wins,
        "race_h2h_losses": race_h2h_losses,
        "qual_h2h_wins": qual_h2h_wins,
        "qual_h2h_losses": qual_h2h_losses,
        "driver_latest_team": driver_latest_team,
        "seen_drivers": seen_drivers,
        "seen_teams": seen_teams,
        "driver_history_rows": driver_history_rows,
        "car_history_rows": car_history_rows,
    }


def compute_season_elo(
    race_meetings_df: pd.DataFrame,
    season_sessions_df: pd.DataFrame,
    results_df: pd.DataFrame,
    season_drivers_df: pd.DataFrame,
    wdc_rank_map: dict | None = None,
    mode: str = "Race + Qualifying",
    include_dnfs: bool = False,
) -> dict:
    """Compute car-adjusted Driver Elo and Car Elo across a full season.

    Returns a dict with:
      - leaderboard: DataFrame of drivers sorted by Driver Elo descending
      - car_ratings: DataFrame of constructors sorted by Car Elo descending
      - driver_history: DataFrame of per-round Driver & Car Elo snapshots
      - car_history: DataFrame of per-round Car Elo snapshots
    """
    weights = SESSION_WEIGHT_MODES.get(mode, SESSION_WEIGHT_MODES["Race + Qualifying"])
    wdc_rank_map = wdc_rank_map or {}

    empty_out = {
        "leaderboard": pd.DataFrame(),
        "car_ratings": pd.DataFrame(),
        "driver_history": pd.DataFrame(),
        "car_history": pd.DataFrame(),
    }
    if race_meetings_df.empty or season_sessions_df.empty or results_df.empty:
        return empty_out

    # Build per-session and fallback driver metadata: (session_key, driver_number) -> info
    sess_drv_info = {}
    latest_drv_info = {}
    team_colors = {}
    if not season_drivers_df.empty:
        for _, r in season_drivers_df.iterrows():
            if pd.isna(r.get("driver_number")):
                continue
            dnum = int(r["driver_number"])
            tname = str(r.get("team_name") or "").strip()
            acr = str(r.get("name_acronym") or dnum).strip()
            fname = str(r.get("full_name") or acr).strip()
            tc = str(r.get("team_colour") or "").lstrip("#")
            color = f"#{tc}" if len(tc) == 6 else ""
            if tname and color and tname not in team_colors:
                team_colors[tname] = color
            info = {
                "acronym": acr,
                "full_name": fname,
                "team_name": tname,
                "team_colour": color,
            }
            if pd.notna(r.get("session_key")):
                sess_drv_info[(int(r["session_key"]), dnum)] = info
            if tname or dnum not in latest_drv_info:
                latest_drv_info[dnum] = info

    sessions_by_mk = defaultdict(list)
    for _, srow in season_sessions_df.iterrows():
        sname = str(srow.get("session_name") or "")
        if sname in _SESSION_ORDER and pd.notna(srow.get("meeting_key")) and pd.notna(srow.get("session_key")):
            sessions_by_mk[int(srow["meeting_key"])].append((
                _SESSION_ORDER[sname],
                int(srow["session_key"]),
                sname,
            ))

    results_by_sk = {int(sk): grp for sk, grp in results_df.groupby("session_key")}
    ordered_meetings = race_meetings_df.sort_values("round_num")

    # Pass 1: estimate each constructor's opening baseline so R1-R6 don't leak car pace into Driver Elo
    p1 = _run_elo_pass(
        ordered_meetings, sessions_by_mk, results_by_sk,
        sess_drv_info, latest_drv_info, team_colors,
        weights, include_dnfs,
        init_car=None, k_driver=K_DRIVER, k_car=K_CAR_PASS1, record_history=False,
    )
    if not p1["seen_drivers"]:
        return empty_out

    raw_init_car = {
        t: 0.65 * p1["early_car"].get(t, BASE_ELO) + 0.35 * p1["car_elo"].get(t, BASE_ELO)
        for t in p1["seen_teams"]
    }
    mean_c = sum(raw_init_car.values()) / len(raw_init_car) if raw_init_car else BASE_ELO
    init_car = {t: BASE_ELO + (v - mean_c) for t, v in raw_init_car.items()}

    # Pass 2: chronological Driver Elo starting all drivers at 1500 with calibrated car priors
    p2 = _run_elo_pass(
        ordered_meetings, sessions_by_mk, results_by_sk,
        sess_drv_info, latest_drv_info, team_colors,
        weights, include_dnfs,
        init_car=init_car, k_driver=K_DRIVER, k_car=K_CAR_PASS2, record_history=True,
    )

    driver_elo = p2["driver_elo"]
    car_elo = p2["car_elo"]
    lb_rows = []
    for dnum in p2["seen_drivers"]:
        info = latest_drv_info.get(dnum, {})
        tname = p2["driver_latest_team"].get(dnum, info.get("team_name", ""))
        pos_gains = p2["driver_pos_vs_car"].get(dnum, [])
        avg_gain = sum(pos_gains) / len(pos_gains) if pos_gains else 0.0
        rw, rl = p2["race_h2h_wins"][dnum], p2["race_h2h_losses"][dnum]
        qw, ql = p2["qual_h2h_wins"][dnum], p2["qual_h2h_losses"][dnum]
        lb_rows.append({
            "driver_number": dnum,
            "acronym": info.get("acronym", str(dnum)),
            "full_name": info.get("full_name", str(dnum)),
            "team_name": tname,
            "team_colour": team_colors.get(tname, info.get("team_colour", "#FFFFFF")),
            "driver_elo": round(driver_elo[dnum], 1),
            "elo_change": round(driver_elo[dnum] - BASE_ELO, 1),
            "peak_elo": round(p2["driver_peak"][dnum], 1),
            "car_elo": round(car_elo[tname], 1) if tname else BASE_ELO,
            "avg_pos_vs_car": round(avg_gain, 2),
            "race_h2h": f"{rw}–{rl}" if (rw + rl) > 0 else "—",
            "race_h2h_wins": rw,
            "race_h2h_total": rw + rl,
            "qual_h2h": f"{qw}–{ql}" if (qw + ql) > 0 else "—",
            "races": p2["driver_races"][dnum],
            "sessions": p2["driver_sessions"][dnum],
            "wdc_rank": wdc_rank_map.get(dnum),
        })

    lb_rows.sort(
        key=lambda r: (driver_elo[r["driver_number"]], p2["driver_peak"][r["driver_number"]], -r["driver_number"]),
        reverse=True,
    )
    leaderboard = pd.DataFrame(lb_rows).reset_index(drop=True)
    leaderboard.insert(0, "elo_rank", range(1, len(leaderboard) + 1))
    leaderboard["rank_vs_wdc"] = leaderboard.apply(
        lambda r: (int(r["wdc_rank"]) - int(r["elo_rank"])) if pd.notna(r["wdc_rank"]) else None,
        axis=1,
    )

    car_rows = [
        {
            "team_name": tname,
            "team_colour": team_colors.get(tname, "#FFFFFF"),
            "car_elo": round(car_elo[tname], 1),
            "elo_change": round(car_elo[tname] - BASE_ELO, 1),
        }
        for tname in p2["seen_teams"]
    ]
    car_ratings = (
        pd.DataFrame(car_rows)
        .sort_values("car_elo", ascending=False)
        .reset_index(drop=True)
    )
    car_ratings.insert(0, "car_rank", range(1, len(car_ratings) + 1))

    return {
        "leaderboard": leaderboard,
        "car_ratings": car_ratings,
        "driver_history": pd.DataFrame(p2["driver_history_rows"]),
        "car_history": pd.DataFrame(p2["car_history_rows"]),
    }
