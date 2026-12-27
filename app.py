import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import json, os, hashlib, time
import numpy as np
from elo import compute_season_elo, SESSION_WEIGHT_MODES

# ── Telemetry module ──────────────────────────────────────────────────────────
try:
    from telemetry import (
        fetch_lap_telemetry, make_channel_map,
        build_fastest_driver_map, make_telemetry_traces, extract_track_outline,
        make_linked_telemetry_figure,
    )
    TELEMETRY_AVAILABLE = True
except ImportError:
    TELEMETRY_AVAILABLE = False

# ── Data layer (FastF1 + OpenF1 unified) ──────────────────────────────────────
try:
    from data_layer import (
        fastf1_available, get_track_outline,
        get_multi_driver_telemetry, get_delta_to_ref,
    )
    DATA_LAYER_AVAILABLE = True
except ImportError:
    DATA_LAYER_AVAILABLE = False
    def fastf1_available(*_args, **_kwargs): return False

# ─── CONFIG ───────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="F1 Analysis Dashboard",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_URL     = "https://api.openf1.org/v1"
CACHE_DIR    = os.path.join(os.path.dirname(__file__), ".f1_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

TEAM_COLORS = {
    "Red Bull Racing": "#4781D7", "Ferrari": "#ED1131",
    "Mercedes": "#00D7B6",        "McLaren": "#F47600",
    "Aston Martin": "#229971",    "Alpine": "#00A1E8",
    "Williams": "#1868DB",        "Racing Bulls": "#6C98FF",
    "RB": "#6692FF",              "Audi": "#F50537",
    "Kick Sauber": "#52E252",     "Cadillac": "#909090",
    "Haas F1 Team": "#9C9FA2",
}
DEFAULT_COLOR = "#FFFFFF"

COMPOUND_COLORS = {
    "SOFT": "#FF4444", "MEDIUM": "#FFCC00", "HARD": "#FFFFFF",
    "INTERMEDIATE": "#44AA44", "WET": "#4488FF", "UNKNOWN": "#888888",
}

SESSION_LAP_COUNTS = {
    "Race": "high", "Sprint": "medium",
    "Practice 1": "medium", "Practice 2": "medium", "Practice 3": "medium",
    "Qualifying": "low", "Sprint Qualifying": "low",
}

# ─── PERSISTENT DISK CACHE ────────────────────────────────────────────────────

def _cache_key(endpoint, params):
    def _to_native(obj):
        if hasattr(obj, "item"): return obj.item()
        if isinstance(obj, dict): return {k: _to_native(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)): return [_to_native(v) for v in obj]
        return obj
    raw = json.dumps({"e": endpoint, "p": _to_native(params)}, sort_keys=True)
    return hashlib.md5(raw.encode()).hexdigest()

def _cache_path(key):
    return os.path.join(CACHE_DIR, f"{key}.json")

def _cache_read(key):
    p = _cache_path(key)
    if os.path.exists(p):
        try:
            with open(p) as f:
                obj = json.load(f)
            # 24-hour TTL for historical data
            if time.time() - obj.get("ts", 0) < 86400:
                return obj["data"]
        except Exception:
            pass
    return None

def _cache_write(key, data):
    try:
        with open(_cache_path(key), "w") as f:
            json.dump({"ts": time.time(), "data": data}, f)
    except Exception:
        pass

# ─── STYLING ──────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@300;400;600;700;900&family=Share+Tech+Mono&display=swap');
  html, body, [class*="css"] { font-family:'Exo 2',sans-serif; background:#0d0d0f; color:#e8e8e8; }
  .stApp { background:#0d0d0f; }
  section[data-testid="stSidebar"] { background:#111115; border-right:1px solid #222230; }
  .metric-card {
    background:linear-gradient(135deg,#16161e,#1c1c28);
    border:1px solid #2a2a3d; border-radius:8px; padding:14px 18px; text-align:center;
  }
  .metric-label {
    font-size:11px; font-weight:600; letter-spacing:2px;
    text-transform:uppercase; color:#888; margin-bottom:5px;
  }
  .metric-value { font-family:'Share Tech Mono',monospace; font-size:20px; font-weight:700; color:#f0f0f0; }
  .section-header {
    font-size:11px; font-weight:700; letter-spacing:3px; text-transform:uppercase;
    color:#e10600; margin-bottom:10px; padding-bottom:5px; border-bottom:1px solid #2a2a3d;
  }
  .avail-badge {
    display:inline-block; padding:2px 8px; border-radius:3px;
    font-size:10px; font-weight:700; letter-spacing:1px; margin:2px;
  }
  .avail-high  { background:#1a4d1a; color:#4fff88; border:1px solid #4fff88; }
  .avail-med   { background:#4d3d00; color:#ffcc00; border:1px solid #ffcc00; }
  .avail-low   { background:#4d0000; color:#ff6666; border:1px solid #ff6666; }
  .stSelectbox label, .stMultiSelect label {
    font-size:11px; font-weight:600; letter-spacing:1.5px;
    text-transform:uppercase; color:#888 !important;
  }
</style>
""", unsafe_allow_html=True)

# ─── API HELPERS ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def fetch(endpoint, **params):
    key = _cache_key(endpoint, params)
    cached = _cache_read(key)
    if cached is not None:
        return cached
    last_err = None
    for attempt in range(4):
        try:
            r = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=20)
            if r.status_code == 404:
                _cache_write(key, [])
                return []
            if r.status_code == 429:
                time.sleep(0.5 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            if isinstance(data, list):
                _cache_write(key, data)
                return data
            return []
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(0.4 * (attempt + 1))
    if last_err is not None:
        st.error(f"API error on /{endpoint}: {last_err}")
    return []

@st.cache_data(ttl=3600)
def fetch_query(endpoint, query_str):
    key = _cache_key(endpoint, {"_q": query_str})
    cached = _cache_read(key)
    if cached is not None:
        return cached
    for attempt in range(4):
        try:
            r = requests.get(f"{BASE_URL}/{endpoint}?{query_str}", timeout=25)
            if r.status_code == 404:
                _cache_write(key, [])
                return []
            if r.status_code == 429:
                time.sleep(0.5 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            if isinstance(data, list):
                _cache_write(key, data)
                return data
            return []
        except Exception:
            if attempt < 3:
                time.sleep(0.4 * (attempt + 1))
    return []

@st.cache_data(ttl=3600)
def get_meetings(year):
    data = fetch("meetings", year=year)
    if not data: return pd.DataFrame()
    return pd.DataFrame(data).sort_values("date_start").reset_index(drop=True)

@st.cache_data(ttl=3600)
def get_season_sessions(year):
    data = fetch("sessions", year=year)
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_season_podiums(min_mk, max_mk):
    data = fetch_query("session_result", f"position<=3&meeting_key>={int(min_mk)}&meeting_key<={int(max_mk)}")
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_season_results(min_mk, max_mk):
    data = fetch_query("session_result", f"meeting_key>={int(min_mk)}&meeting_key<={int(max_mk)}")
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_season_drivers_all(min_mk, max_mk):
    data = fetch_query("drivers", f"meeting_key>={int(min_mk)}&meeting_key<={int(max_mk)}")
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_championship_drivers(min_mk, max_mk):
    data = fetch_query("championship_drivers", f"meeting_key>={int(min_mk)}&meeting_key<={int(max_mk)}")
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_championship_teams(min_mk, max_mk):
    data = fetch_query("championship_teams", f"meeting_key>={int(min_mk)}&meeting_key<={int(max_mk)}")
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_season_driver_map(race_session_keys):
    """Build driver_number -> info dict from the latest (and earliest) race sessions."""
    dmap = {}
    keys_to_check = []
    if race_session_keys:
        keys_to_check.append(int(race_session_keys[-1]))
        if len(race_session_keys) > 1:
            keys_to_check.append(int(race_session_keys[0]))
        if len(race_session_keys) > 2:
            keys_to_check.append(int(race_session_keys[len(race_session_keys) // 2]))
    for sk in keys_to_check:
        df = get_drivers(sk)
        if df.empty:
            continue
        for _, r in df.iterrows():
            num = int(r["driver_number"])
            if num not in dmap:
                tc = str(r.get("team_colour") or "").lstrip("#")
                color = f"#{tc}" if len(tc) == 6 else driver_color(r.get("team_name", ""))
                dmap[num] = {
                    "acronym":   r.get("name_acronym", str(num)),
                    "full_name": r.get("full_name", str(num)),
                    "team_name": r.get("team_name", ""),
                    "color":     color,
                }
    return dmap

@st.cache_data(ttl=3600)
def get_sessions(meeting_key):
    data = fetch("sessions", meeting_key=meeting_key)
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_drivers(session_key):
    data = fetch("drivers", session_key=session_key)
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_laps(session_key, driver_number=None):
    params = {"session_key": session_key}
    if driver_number: params["driver_number"] = driver_number
    data = fetch("laps", **params)
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_stints(session_key):
    data = fetch("stints", session_key=session_key)
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_position(session_key):
    data = fetch("position", session_key=session_key)
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_weather(session_key):
    data = fetch("weather", session_key=session_key)
    return pd.DataFrame(data) if data else pd.DataFrame()

@st.cache_data(ttl=3600)
def get_team_radio(session_key, driver_number):
    data = fetch("team_radio", session_key=session_key, driver_number=driver_number)
    return pd.DataFrame(data) if data else pd.DataFrame()

# ─── UTILS ────────────────────────────────────────────────────────────────────

def fmt_time(seconds):
    try:
        s = float(seconds)
        if pd.isna(s) or s <= 0: return "—"
        m = int(s // 60)
        return f"{m}:{s - m*60:06.3f}"
    except: return "—"

def fmt_delta(delta):
    try:
        d = float(delta)
        return f"+{d:.3f}s" if d > 0 else f"{d:.3f}s"
    except: return "—"

def driver_color(team_name):
    for k, v in TEAM_COLORS.items():
        if k.lower() in str(team_name).lower(): return v
    return DEFAULT_COLOR

def hex_to_rgba(hex_color, alpha=0.3):
    h = hex_color.lstrip("#")
    if len(h) == 6:
        r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
        return f"rgba({r},{g},{b},{alpha})"
    return f"rgba(200,200,200,{alpha})"

# ─── HEADER ───────────────────────────────────────────────────────────────────

st.markdown("""
<h1 style='margin-bottom:0;color:#ffffff;font-size:2.2rem;'>
  🏎️ F1 <span style='color:#e10600;'>ANALYSIS</span> DASHBOARD
</h1>
<p style='color:#555;font-size:13px;margin-top:2px;letter-spacing:2px;'>
  POWERED BY OPENF1 API · 2026 / 2025 SEASONS
</p>
""", unsafe_allow_html=True)
st.divider()

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="section-header">🗓 Session Selection</div>', unsafe_allow_html=True)
    year = st.selectbox("Season", [2026, 2025], index=0)
    raw_meetings_df = get_meetings(year)

    if raw_meetings_df.empty:
        st.warning(f"No data for {year} yet.")
        st.stop()

    season_sessions_df = get_season_sessions(year)
    min_mk = int(raw_meetings_df["meeting_key"].min())
    max_mk = int(raw_meetings_df["meeting_key"].max())
    season_podiums_df = get_season_podiums(min_mk, max_mk)

    # Filter out cancelled / unrun meetings that have no results
    valid_mks = set(season_podiums_df["meeting_key"].unique()) if not season_podiums_df.empty else set(raw_meetings_df["meeting_key"].unique())
    active_meetings_df = raw_meetings_df[raw_meetings_df["meeting_key"].isin(valid_mks)].copy()
    if active_meetings_df.empty:
        active_meetings_df = raw_meetings_df.copy()

    # Separate Championship Grand Prix races from Pre-Season Testing
    is_test_mask = active_meetings_df["meeting_name"].astype(str).str.contains("Testing", case=False, na=False)
    race_meetings_df = active_meetings_df[~is_test_mask].reset_index(drop=True)
    race_meetings_df["round_num"] = range(1, len(race_meetings_df) + 1)

    include_testing = st.checkbox("Include Pre-Season Testing", value=False)
    if include_testing:
        test_meetings_df = active_meetings_df[is_test_mask].reset_index(drop=True)
        test_meetings_df["round_num"] = 0
        meetings_df = pd.concat([test_meetings_df, race_meetings_df], ignore_index=True)
    else:
        meetings_df = race_meetings_df.copy()

    if meetings_df.empty:
        st.warning(f"No completed races for {year} yet.")
        st.stop()

    def _fmt_meeting_label(row):
        name = row.get("meeting_name", row.get("country_name", "?"))
        loc = row.get("location", "")
        date_str = str(row.get("date_start", ""))[:10]
        rnum = int(row.get("round_num", 0))
        if rnum == 0:
            meta = ", ".join(p for p in [loc, date_str] if p)
            return f"TEST · {name} ({meta})" if meta else f"TEST · {name}"
        return f"R{rnum} · {name}"

    meeting_labels = meetings_df.apply(_fmt_meeting_label, axis=1).tolist()
    meeting_idx = st.selectbox("Grand Prix", range(len(meeting_labels)),
                               format_func=lambda i: meeting_labels[i],
                               index=len(meeting_labels)-1)
    selected_meeting = meetings_df.iloc[meeting_idx]
    meeting_key      = int(selected_meeting["meeting_key"])
    # Use location string for FastF1 lookup — avoids index mismatch when
    # calendar has gaps (pre-season tests, cancelled rounds, etc.)
    meeting_location = str(
        selected_meeting.get("meeting_name",
        selected_meeting.get("meeting_official_name",
        selected_meeting.get("country_name", str(meeting_idx + 1)))))

    if not season_sessions_df.empty:
        sessions_df = season_sessions_df[season_sessions_df["meeting_key"] == meeting_key].sort_values("date_start").reset_index(drop=True)
    else:
        sessions_df = get_sessions(meeting_key)
    if sessions_df.empty:
        st.warning("No sessions found.")
        st.stop()

    # ── Data availability badges ──────────────────────────────────────────
    st.markdown('<div class="section-header" style="margin-top:10px;">Session Availability</div>',
                unsafe_allow_html=True)
    badge_html = ""
    for _, s in sessions_df.iterrows():
        sname = s.get("session_name","?")
        level = SESSION_LAP_COUNTS.get(sname, "medium")
        badge_class = {"high":"avail-high","medium":"avail-med","low":"avail-low"}[level]
        badge_html += f'<span class="avail-badge {badge_class}">{sname}</span>'
    st.markdown(badge_html, unsafe_allow_html=True)
    st.caption("🟢 Rich data  🟡 Moderate  🔴 Sparse (telemetry may not load)")

    session_types = sessions_df["session_name"].tolist()
    session_idx = st.selectbox("Session", range(len(session_types)),
                               format_func=lambda i: session_types[i],
                               index=len(session_types)-1)
    selected_session = sessions_df.iloc[session_idx]
    session_key  = int(selected_session["session_key"])
    session_type = selected_session.get("session_name","")

    # Warn if sparse session selected for telemetry
    if SESSION_LAP_COUNTS.get(session_type,"medium") == "low":
        st.warning("⚠️ Qualifying sessions have few laps — Track Telemetry tab may have no data. "
                   "Practice sessions work best.")

    st.markdown("---")
    st.markdown('<div class="section-header">🏁 Drivers</div>', unsafe_allow_html=True)
    drivers_df = get_drivers(session_key)
    if drivers_df.empty:
        st.warning("No driver data for this session.")
        selected_drivers = pd.DataFrame()
    else:
        driver_labels = drivers_df.apply(
            lambda r: f"{r.get('name_acronym','???')} — {r.get('full_name','?')}", axis=1
        ).tolist()
        selected_driver_indices = st.multiselect(
            "Compare Drivers (up to 5)",
            options=range(len(driver_labels)),
            format_func=lambda i: driver_labels[i],
            default=list(range(min(3, len(driver_labels)))),
            max_selections=5,
        )
        if not selected_driver_indices:
            st.info("Select at least one driver for session analysis.")
            selected_drivers = pd.DataFrame()
        else:
            selected_drivers = drivers_df.iloc[selected_driver_indices].reset_index(drop=True)

    st.markdown("---")
    st.markdown('<div class="section-header">⚙️ Options</div>', unsafe_allow_html=True)
    exclude_pits = st.toggle("Exclude pit-out / in-laps", value=True)
    show_tyre    = st.toggle("Show tyre compound",         value=True)

    st.markdown("---")
    st.markdown('<div class="section-header">💾 Cache</div>', unsafe_allow_html=True)
    cache_files = [f for f in os.listdir(CACHE_DIR) if f.endswith(".json")]
    st.caption(f"{len(cache_files)} items cached to disk")
    if st.button("🗑 Clear cache"):
        for f in cache_files:
            try: os.remove(os.path.join(CACHE_DIR, f))
            except: pass
        st.cache_data.clear()
        st.success("Cache cleared!")
        st.rerun()

# ─── LOAD LAP DATA ────────────────────────────────────────────────────────────

all_laps = []
if not selected_drivers.empty:
    with st.spinner("Fetching lap data…"):
        prog = st.progress(0)
        for i, (_, row) in enumerate(selected_drivers.iterrows()):
            drv_num = int(row["driver_number"])
            laps = get_laps(session_key, drv_num)
            if not laps.empty:
                laps["driver_number"] = drv_num
                laps["acronym"]       = row.get("name_acronym", str(drv_num))
                laps["team_name"]     = row.get("team_name", "")
                laps["team_colour"]   = row.get("team_colour", driver_color(row.get("team_name","")))
                all_laps.append(laps)
            prog.progress((i+1)/len(selected_drivers))
        prog.empty()

if all_laps:
    laps_df = pd.concat(all_laps, ignore_index=True)
    for col in ["duration_sector_1","duration_sector_2","duration_sector_3","lap_duration","lap_number"]:
        if col in laps_df.columns:
            laps_df[col] = pd.to_numeric(laps_df[col], errors="coerce")

    if exclude_pits:
        laps_df = laps_df[laps_df.get("is_pit_out_lap", pd.Series(False, index=laps_df.index)) != True]
        laps_df = laps_df[laps_df["lap_duration"].notna() & (laps_df["lap_duration"] > 0)]

    # Tyre compound
    stints_df = get_stints(session_key) if show_tyre else pd.DataFrame()
    if show_tyre and not stints_df.empty:
        stints_df["driver_number"] = pd.to_numeric(stints_df["driver_number"], errors="coerce")
        def _compound(row):
            ds = stints_df[stints_df["driver_number"] == row["driver_number"]]
            for _, st_ in ds.iterrows():
                if st_.get("lap_start",0) <= row["lap_number"] <= st_.get("lap_end",9999):
                    return st_.get("compound","UNKNOWN")
            return "UNKNOWN"
        laps_df["compound"] = laps_df.apply(_compound, axis=1)
    else:
        laps_df["compound"] = "UNKNOWN"
else:
    laps_df = pd.DataFrame()

# ─── SUMMARY METRICS ──────────────────────────────────────────────────────────

if not selected_drivers.empty and all_laps:
    st.markdown(f"""
    <div class='section-header'>📊 {selected_meeting.get('meeting_name','').upper()} · {session_type.upper()}</div>
    """, unsafe_allow_html=True)

    mcols = st.columns(len(selected_drivers))
    for i, (_, drv) in enumerate(selected_drivers.iterrows()):
        dl = laps_df[laps_df["acronym"] == drv.get("name_acronym")]
        color = f"#{str(drv.get('team_colour','ffffff')).lstrip('#')}"
        with mcols[i]:
            st.markdown(f"""
            <div class='metric-card' style='border-top:3px solid {color};'>
              <div style='font-size:17px;font-weight:900;color:{color};letter-spacing:2px;'>{drv.get('name_acronym','???')}</div>
              <div style='font-size:11px;color:#555;margin-bottom:8px;'>{drv.get('team_name','')}</div>
              <div class='metric-label'>Best Lap</div>
              <div class='metric-value'>{fmt_time(dl['lap_duration'].min() if not dl.empty else None)}</div>
              <div style='margin-top:8px;display:flex;justify-content:space-around;'>
                {''.join(f"<div><div class='metric-label'>S{j+1}</div><div style='font-family:monospace;font-size:12px;color:#ccc;'>{fmt_time(dl[f'duration_sector_{j+1}'].min() if f'duration_sector_{j+1}' in dl else None)}</div></div>" for j in range(3))}
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

# ─── TABS ─────────────────────────────────────────────────────────────────────

tab_season, tab_elo, tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    f"🏆 {year} Season",
    "🏅 Driver Elo",
    "📈 Lap Times",
    "🔵 Sector Breakdown",
    "⚡ Sector Delta",
    "🗺️ Track Telemetry",
    "🏁 Race Position",
    "🔧 Tyre Strategy",
    "📻 Team Radio",
    "📋 Lap Table",
    "🔬 Corner Analysis",
])

# ── helpers shared across tabs ────────────────────────────────────────────────
sectors      = ["duration_sector_1","duration_sector_2","duration_sector_3"]
sector_labels = ["Sector 1","Sector 2","Sector 3"]

def drv_color_str(drv_row):
    tc = str(drv_row.get("team_colour") or "").lstrip("#")
    if len(tc) == 6:
        return f"#{tc}"
    return driver_color(drv_row.get("team_name", ""))

# ══════════════════════════════════════════════════════════════════════════════
# TAB 0 — SEASON OVERVIEW (ALL RACES, RESULTS & CHAMPIONSHIP STANDINGS)
# ══════════════════════════════════════════════════════════════════════════════
with tab_season:
    st.markdown(f'<div class="section-header">🏆 {year} Season Overview — All {len(race_meetings_df)} Races</div>',
                unsafe_allow_html=True)

    # Identify Race, Qualifying, and Sprint session keys per meeting
    race_sk_by_mk = {}
    qual_sk_by_mk = {}
    sprint_sk_by_mk = {}
    if not season_sessions_df.empty:
        for _, srow in season_sessions_df.iterrows():
            mk_i = int(srow["meeting_key"])
            sk_i = int(srow["session_key"])
            sn_i = str(srow.get("session_name", ""))
            if sn_i == "Race":
                race_sk_by_mk[mk_i] = sk_i
            elif sn_i == "Qualifying":
                qual_sk_by_mk[mk_i] = sk_i
            elif sn_i == "Sprint":
                sprint_sk_by_mk[mk_i] = sk_i

    ordered_race_sks = [race_sk_by_mk[int(m["meeting_key"])] for _, m in race_meetings_df.iterrows()
                        if int(m["meeting_key"]) in race_sk_by_mk]
    season_drv_map = get_season_driver_map(tuple(ordered_race_sks))

    def _drv_label(num):
        if pd.isna(num):
            return "—"
        info = season_drv_map.get(int(num))
        if info:
            return f"{info['acronym']} ({info['team_name']})" if info["team_name"] else info["acronym"]
        return f"#{int(num)}"

    def _drv_short(num):
        if pd.isna(num):
            return "—"
        info = season_drv_map.get(int(num))
        return info["acronym"] if info else f"#{int(num)}"

    # Build lookup: (session_key, position) -> driver_number
    podium_lookup = {}
    if not season_podiums_df.empty:
        for _, pr in season_podiums_df.iterrows():
            if pd.notna(pr.get("session_key")) and pd.notna(pr.get("position")) and pd.notna(pr.get("driver_number")):
                podium_lookup[(int(pr["session_key"]), int(pr["position"]))] = int(pr["driver_number"])

    # Build full race calendar table
    cal_rows = []
    win_counts = {}
    for _, m in race_meetings_df.iterrows():
        mk_i = int(m["meeting_key"])
        r_sk = race_sk_by_mk.get(mk_i)
        q_sk = qual_sk_by_mk.get(mk_i)
        sp_sk = sprint_sk_by_mk.get(mk_i)

        p1 = podium_lookup.get((r_sk, 1)) if r_sk else None
        p2 = podium_lookup.get((r_sk, 2)) if r_sk else None
        p3 = podium_lookup.get((r_sk, 3)) if r_sk else None
        pole = podium_lookup.get((q_sk, 1)) if q_sk else None
        sp_win = podium_lookup.get((sp_sk, 1)) if sp_sk else None

        if p1 is not None:
            win_counts[p1] = win_counts.get(p1, 0) + 1

        date_str = str(m.get("date_start", ""))[:10]
        cal_rows.append({
            "Round": f"R{int(m['round_num'])}",
            "Grand Prix": m.get("meeting_name", "?"),
            "Location": m.get("location", m.get("country_name", "?")),
            "Date": date_str,
            "Pole": _drv_short(pole) if pole is not None else "—",
            "Winner (P1)": _drv_label(p1) if p1 is not None else "—",
            "P2": _drv_short(p2) if p2 is not None else "—",
            "P3": _drv_short(p3) if p3 is not None else "—",
            "Sprint": _drv_short(sp_win) if sp_win is not None else "—",
        })
    cal_df = pd.DataFrame(cal_rows)

    # Championship standings data
    champ_drv_df = get_championship_drivers(min_mk, max_mk)
    champ_team_df = get_championship_teams(min_mk, max_mk)

    # Compute final standings from the latest completed race session
    last_race_sk = ordered_race_sks[-1] if ordered_race_sks else None
    wdc_final = pd.DataFrame()
    if not champ_drv_df.empty and last_race_sk is not None:
        wdc_final = champ_drv_df[champ_drv_df["session_key"] == last_race_sk].copy()
        if wdc_final.empty:
            wdc_final = champ_drv_df.sort_values("session_key").drop_duplicates("driver_number", keep="last").copy()
        wdc_final["position_current"] = pd.to_numeric(wdc_final["position_current"], errors="coerce")
        wdc_final["points_current"] = pd.to_numeric(wdc_final["points_current"], errors="coerce")
        wdc_final = wdc_final.dropna(subset=["position_current"]).sort_values("position_current").reset_index(drop=True)

    wcc_final = pd.DataFrame()
    if not champ_team_df.empty and last_race_sk is not None:
        wcc_final = champ_team_df[champ_team_df["session_key"] == last_race_sk].copy()
        if wcc_final.empty:
            wcc_final = champ_team_df.sort_values("session_key").drop_duplicates("team_name", keep="last").copy()
        wcc_final["position_current"] = pd.to_numeric(wcc_final["position_current"], errors="coerce")
        wcc_final["points_current"] = pd.to_numeric(wcc_final["points_current"], errors="coerce")
        wcc_final = wcc_final.dropna(subset=["position_current"]).sort_values("position_current").reset_index(drop=True)

    # Top KPI cards
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f"<div class='metric-card' style='border-top:3px solid #e10600;'>"
        f"<div class='metric-label'>Races Completed</div>"
        f"<div class='metric-value'>{len(race_meetings_df)}</div>"
        f"<div style='font-size:11px;color:#777;'>{year} Championship</div></div>",
        unsafe_allow_html=True)

    if not wdc_final.empty:
        top_d_num = int(wdc_final.iloc[0]["driver_number"])
        top_d_pts = wdc_final.iloc[0]["points_current"]
        top_d_info = season_drv_map.get(top_d_num, {"acronym": f"#{top_d_num}", "full_name": f"#{top_d_num}", "team_name": "", "color": "#fff"})
        k2.markdown(
            f"<div class='metric-card' style='border-top:3px solid {top_d_info['color']};'>"
            f"<div class='metric-label'>Drivers' Leader</div>"
            f"<div class='metric-value' style='color:{top_d_info['color']};'>{top_d_info['acronym']}</div>"
            f"<div style='font-size:11px;color:#aaa;'>{top_d_info['full_name']} · {top_d_pts:.0f} pts</div></div>",
            unsafe_allow_html=True)
    else:
        k2.markdown("<div class='metric-card'><div class='metric-label'>Drivers' Leader</div><div class='metric-value'>—</div></div>", unsafe_allow_html=True)

    if not wcc_final.empty:
        top_t_name = str(wcc_final.iloc[0]["team_name"])
        top_t_pts = wcc_final.iloc[0]["points_current"]
        top_t_col = driver_color(top_t_name)
        k3.markdown(
            f"<div class='metric-card' style='border-top:3px solid {top_t_col};'>"
            f"<div class='metric-label'>Constructors' Leader</div>"
            f"<div class='metric-value' style='font-size:17px;color:{top_t_col};'>{top_t_name}</div>"
            f"<div style='font-size:11px;color:#aaa;'>{top_t_pts:.0f} pts</div></div>",
            unsafe_allow_html=True)
    else:
        k3.markdown("<div class='metric-card'><div class='metric-label'>Constructors' Leader</div><div class='metric-value'>—</div></div>", unsafe_allow_html=True)

    k4.markdown(
        f"<div class='metric-card' style='border-top:3px solid #ffcc00;'>"
        f"<div class='metric-label'>Different Winners</div>"
        f"<div class='metric-value'>{len(win_counts)}</div>"
        f"<div style='font-size:11px;color:#777;'>across {sum(win_counts.values())} Grands Prix</div></div>",
        unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Full Race Calendar & Results Table
    st.markdown(f'<div class="section-header">🗓 {year} Race Calendar & Results</div>', unsafe_allow_html=True)
    st.caption("Select any Grand Prix in the sidebar to inspect full lap times, sectors, telemetry, strategy, team radio, and corner analysis.")
    st.dataframe(cal_df, use_container_width=True, hide_index=True, height=min(620, 42 * len(cal_df) + 38))
    st.download_button(f"⬇️ Export {year} race calendar (CSV)", cal_df.to_csv(index=False),
                       file_name=f"f1_{year}_calendar_results.csv", mime="text/csv")

    # Race Wins Breakdown
    if win_counts:
        st.markdown('<div class="section-header" style="margin-top:16px;">🏁 Grand Prix Wins by Driver</div>', unsafe_allow_html=True)
        win_items = sorted(win_counts.items(), key=lambda kv: kv[1], reverse=True)
        w_names = [f"{season_drv_map.get(n, {}).get('acronym', f'#{n}')} — {season_drv_map.get(n, {}).get('full_name', '')}".strip(" —") for n, _ in win_items]
        w_vals = [cnt for _, cnt in win_items]
        w_cols = [season_drv_map.get(n, {}).get("color", "#e10600") for n, _ in win_items]
        fig_wins = go.Figure(go.Bar(
            x=w_vals, y=w_names, orientation="h",
            marker_color=w_cols, marker_line=dict(color="#000", width=1),
            text=w_vals, textposition="outside",
            hovertemplate="<b>%{y}</b><br>Wins: %{x}<extra></extra>",
        ))
        fig_wins.update_layout(
            template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
            font=dict(family="Exo 2", color="#ccc"),
            xaxis=dict(title="Race Wins", dtick=1, gridcolor="#222"),
            yaxis=dict(autorange="reversed"),
            height=max(220, 38 * len(win_items) + 60),
            margin=dict(l=10, r=30, t=15, b=10),
        )
        st.plotly_chart(fig_wins, use_container_width=True)

    # Championship Standings Tables
    if not wdc_final.empty or not wcc_final.empty:
        st.markdown(f'<div class="section-header" style="margin-top:16px;">🏆 {year} Championship Standings</div>', unsafe_allow_html=True)
        sc_left, sc_right = st.columns(2)
        with sc_left:
            st.markdown("**Drivers' Championship (WDC)**")
            if not wdc_final.empty:
                wdc_tbl = pd.DataFrame([{
                    "Pos": int(r["position_current"]),
                    "Driver": season_drv_map.get(int(r["driver_number"]), {}).get("acronym", f"#{int(r['driver_number'])}"),
                    "Name": season_drv_map.get(int(r["driver_number"]), {}).get("full_name", f"#{int(r['driver_number'])}"),
                    "Team": season_drv_map.get(int(r["driver_number"]), {}).get("team_name", ""),
                    "Wins": win_counts.get(int(r["driver_number"]), 0),
                    "Points": float(r["points_current"]),
                } for _, r in wdc_final.iterrows()])
                st.dataframe(wdc_tbl, use_container_width=True, hide_index=True, height=460)
        with sc_right:
            st.markdown("**Constructors' Championship (WCC)**")
            if not wcc_final.empty:
                wcc_tbl = pd.DataFrame([{
                    "Pos": int(r["position_current"]),
                    "Constructor": r["team_name"],
                    "Points": float(r["points_current"]),
                } for _, r in wcc_final.iterrows()])
                st.dataframe(wcc_tbl, use_container_width=True, hide_index=True, height=460)

    # Championship Points Progression Charts
    if not champ_drv_df.empty and race_sk_by_mk:
        st.markdown(f'<div class="section-header" style="margin-top:16px;">📈 {year} Championship Points Progression</div>', unsafe_allow_html=True)
        sk_to_round = {race_sk_by_mk[int(m["meeting_key"])]: f"R{int(m['round_num'])}"
                       for _, m in race_meetings_df.iterrows() if int(m["meeting_key"]) in race_sk_by_mk}
        sk_to_rnum = {race_sk_by_mk[int(m["meeting_key"])]: int(m["round_num"])
                      for _, m in race_meetings_df.iterrows() if int(m["meeting_key"]) in race_sk_by_mk}

        prog_c1, prog_c2 = st.columns(2)
        with prog_c1:
            drv_prog = champ_drv_df[champ_drv_df["session_key"].isin(sk_to_round)].copy()
            drv_prog["round_num"] = drv_prog["session_key"].map(sk_to_rnum)
            drv_prog["round_lbl"] = drv_prog["session_key"].map(sk_to_round)
            drv_prog["points_current"] = pd.to_numeric(drv_prog["points_current"], errors="coerce")
            top10_nums = wdc_final["driver_number"].astype(int).head(10).tolist() if not wdc_final.empty else []
            fig_wdc = go.Figure()
            for dnum in top10_nums:
                sub = drv_prog[drv_prog["driver_number"] == dnum].sort_values("round_num")
                if sub.empty:
                    continue
                dinfo = season_drv_map.get(dnum, {"acronym": f"#{dnum}", "color": "#fff"})
                fig_wdc.add_trace(go.Scatter(
                    x=sub["round_lbl"], y=sub["points_current"],
                    mode="lines+markers", name=dinfo["acronym"],
                    line=dict(color=dinfo["color"], width=2),
                    marker=dict(size=4),
                    hovertemplate=f"<b>{dinfo['acronym']}</b> %{{x}}: %{{y:.0f}} pts<extra></extra>",
                ))
            fig_wdc.update_layout(
                title=dict(text="Top 10 Drivers", font=dict(size=13, color="#ccc")),
                template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                font=dict(family="Exo 2", color="#ccc"),
                xaxis=dict(title="Round", gridcolor="#222"),
                yaxis=dict(title="Points", gridcolor="#222"),
                legend=dict(bgcolor="#0d0d0f", bordercolor="#333", borderwidth=1),
                hovermode="x unified", height=400, margin=dict(l=10, r=10, t=35, b=10),
            )
            st.plotly_chart(fig_wdc, use_container_width=True)

        with prog_c2:
            if not champ_team_df.empty:
                team_prog = champ_team_df[champ_team_df["session_key"].isin(sk_to_round)].copy()
                team_prog["round_num"] = team_prog["session_key"].map(sk_to_rnum)
                team_prog["round_lbl"] = team_prog["session_key"].map(sk_to_round)
                team_prog["points_current"] = pd.to_numeric(team_prog["points_current"], errors="coerce")
                team_order = wcc_final["team_name"].tolist() if not wcc_final.empty else team_prog["team_name"].unique().tolist()
                fig_wcc = go.Figure()
                for tname in team_order:
                    sub = team_prog[team_prog["team_name"] == tname].sort_values("round_num")
                    if sub.empty:
                        continue
                    tcol = driver_color(tname)
                    fig_wcc.add_trace(go.Scatter(
                        x=sub["round_lbl"], y=sub["points_current"],
                        mode="lines+markers", name=tname,
                        line=dict(color=tcol, width=2),
                        marker=dict(size=4),
                        hovertemplate=f"<b>{tname}</b> %{{x}}: %{{y:.0f}} pts<extra></extra>",
                    ))
                fig_wcc.update_layout(
                    title=dict(text="Constructors", font=dict(size=13, color="#ccc")),
                    template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                    font=dict(family="Exo 2", color="#ccc"),
                    xaxis=dict(title="Round", gridcolor="#222"),
                    yaxis=dict(title="Points", gridcolor="#222"),
                    legend=dict(bgcolor="#0d0d0f", bordercolor="#333", borderwidth=1),
                    hovermode="x unified", height=400, margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig_wcc, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 0B — CAR-ADJUSTED DRIVER ELO RATINGS
# ══════════════════════════════════════════════════════════════════════════════
with tab_elo:
    st.markdown(
        f'<div class="section-header">🏅 {year} Car-Adjusted Driver Elo — Skill Independent of Machinery</div>',
        unsafe_allow_html=True,
    )

    elo_c1, elo_c2 = st.columns([3, 1])
    with elo_c1:
        elo_mode = st.radio(
            "Session weighting",
            list(SESSION_WEIGHT_MODES.keys()),
            horizontal=True,
            key=f"elo_mode_{year}",
        )
    with elo_c2:
        elo_include_dnfs = st.checkbox(
            "Count DNFs as losses",
            value=False,
            key=f"elo_dnfs_{year}",
            help="Off by default so mechanical failures do not unfairly penalize Driver Elo.",
        )

    if race_meetings_df.empty:
        st.info(f"No completed race results available for {year}.")
    else:
        elo_min_mk = int(race_meetings_df["meeting_key"].min())
        elo_max_mk = int(race_meetings_df["meeting_key"].max())

        with st.spinner(f"Computing {year} car-adjusted Driver Elo…"):
            all_res_df = get_season_results(elo_min_mk, elo_max_mk)
            all_drv_df = get_season_drivers_all(elo_min_mk, elo_max_mk)

        # Build WDC rank map from cached championship standings
        wdc_rank_map = {}
        wdc_elo_df = get_championship_drivers(elo_min_mk, elo_max_mk)
        if not wdc_elo_df.empty and "meeting_key" in wdc_elo_df.columns:
            latest_mk_elo = int(race_meetings_df.sort_values("round_num").iloc[-1]["meeting_key"])
            wdc_latest_elo = wdc_elo_df[wdc_elo_df["meeting_key"] == latest_mk_elo]
            if wdc_latest_elo.empty:
                wdc_latest_elo = wdc_elo_df.sort_values("session_key").drop_duplicates("driver_number", keep="last")
            for _, wr in wdc_latest_elo.iterrows():
                if pd.notna(wr.get("driver_number")) and pd.notna(wr.get("position_current")):
                    wdc_rank_map[int(wr["driver_number"])] = int(wr["position_current"])

        elo_out = compute_season_elo(
            race_meetings_df,
            season_sessions_df,
            all_res_df,
            all_drv_df,
            wdc_rank_map=wdc_rank_map,
            mode=elo_mode,
            include_dnfs=elo_include_dnfs,
        )
        lb_df = elo_out["leaderboard"]
        car_df = elo_out["car_ratings"]
        drv_hist = elo_out["driver_history"]
        car_hist = elo_out["car_history"]

        if lb_df.empty:
            st.warning(f"Not enough classified session results to compute Driver Elo for {year}.")
        else:
            # ── KPI Cards ─────────────────────────────────────────────────
            top_drv = lb_df.iloc[0]
            top_car = car_df.iloc[0] if not car_df.empty else None

            min_races_kpi = max(3, len(race_meetings_df) // 4)
            reg_df = lb_df[lb_df["races"] >= min_races_kpi]
            if reg_df.empty:
                reg_df = lb_df

            outperf_df = reg_df[reg_df["rank_vs_wdc"].notna()].sort_values(
                ["rank_vs_wdc", "driver_elo"], ascending=[False, False]
            )
            best_outperf = outperf_df.iloc[0] if not outperf_df.empty else reg_df.iloc[0]

            h2h_df = reg_df[reg_df["race_h2h_total"] >= min_races_kpi].copy()
            if not h2h_df.empty:
                h2h_df["_pct"] = h2h_df["race_h2h_wins"] / h2h_df["race_h2h_total"]
                best_h2h = h2h_df.sort_values(["_pct", "race_h2h_wins"], ascending=[False, False]).iloc[0]
            else:
                best_h2h = None

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                tc = top_drv["team_colour"] or driver_color(top_drv["team_name"])
                st.markdown(f"""
                <div class='metric-card' style='border-top:3px solid {tc};'>
                  <div class='metric-label'>#1 Driver Elo</div>
                  <div class='metric-value' style='color:{tc};'>{top_drv['acronym']} · {top_drv['driver_elo']:.1f}</div>
                  <div style='font-size:11px;color:#888;margin-top:4px;'>{top_drv['team_name']} ({top_drv['elo_change']:+.1f} vs 1500)</div>
                </div>""", unsafe_allow_html=True)
            with k2:
                oc = best_outperf["team_colour"] or driver_color(best_outperf["team_name"])
                ov = best_outperf["rank_vs_wdc"]
                ov_str = f"{int(ov):+d} vs WDC" if pd.notna(ov) else f"{best_outperf['avg_pos_vs_car']:+.2f} pos"
                ov_sub = (f"Elo #{int(best_outperf['elo_rank'])} vs WDC #{int(best_outperf['wdc_rank'])} ({best_outperf['team_name']})"
                          if pd.notna(best_outperf.get("wdc_rank")) else best_outperf["team_name"])
                st.markdown(f"""
                <div class='metric-card' style='border-top:3px solid {oc};'>
                  <div class='metric-label'>Biggest Car Outperformer</div>
                  <div class='metric-value' style='color:{oc};'>{best_outperf['acronym']} · {ov_str}</div>
                  <div style='font-size:11px;color:#888;margin-top:4px;'>{ov_sub}</div>
                </div>""", unsafe_allow_html=True)
            with k3:
                if top_car is not None:
                    cc = top_car["team_colour"] or driver_color(top_car["team_name"])
                    st.markdown(f"""
                    <div class='metric-card' style='border-top:3px solid {cc};'>
                      <div class='metric-label'>#1 Car Elo</div>
                      <div class='metric-value' style='color:{cc};'>{top_car['car_elo']:.1f}</div>
                      <div style='font-size:11px;color:#888;margin-top:4px;'>{top_car['team_name']} ({top_car['elo_change']:+.1f} vs 1500)</div>
                    </div>""", unsafe_allow_html=True)
            with k4:
                if best_h2h is not None:
                    hc = best_h2h["team_colour"] or driver_color(best_h2h["team_name"])
                    hpct = int(round(100 * best_h2h["race_h2h_wins"] / best_h2h["race_h2h_total"]))
                    st.markdown(f"""
                    <div class='metric-card' style='border-top:3px solid {hc};'>
                      <div class='metric-label'>Top Teammate Race H2H</div>
                      <div class='metric-value' style='color:{hc};'>{best_h2h['acronym']} · {best_h2h['race_h2h']}</div>
                      <div style='font-size:11px;color:#888;margin-top:4px;'>{hpct}% win rate ({best_h2h['team_name']})</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Leaderboard Table ─────────────────────────────────────────
            st.markdown('<div class="section-header">Car-Adjusted Driver Elo Leaderboard</div>', unsafe_allow_html=True)
            disp_lb = pd.DataFrame({
                "Elo #": lb_df["elo_rank"],
                "Driver": lb_df.apply(lambda r: f"{r['acronym']} — {r['full_name']}", axis=1),
                "Team": lb_df["team_name"],
                "Driver Elo": lb_df["driver_elo"],
                "Δ vs 1500": lb_df["elo_change"].apply(lambda x: f"{x:+.1f}"),
                "Car Elo": lb_df["car_elo"],
                "WDC #": lb_df["wdc_rank"].apply(lambda x: int(x) if pd.notna(x) else "—"),
                "Elo vs WDC": lb_df["rank_vs_wdc"].apply(lambda x: f"{int(x):+d}" if pd.notna(x) else "—"),
                "Pos vs Car Exp": lb_df["avg_pos_vs_car"].apply(lambda x: f"{x:+.2f}"),
                "Race H2H": lb_df["race_h2h"],
                "Quali H2H": lb_df["qual_h2h"],
                "Races": lb_df["races"],
            })
            st.dataframe(disp_lb, use_container_width=True, hide_index=True, height=min(760, 42 + 35 * len(disp_lb)))
            st.download_button(
                f"⬇️ Export {year} Driver Elo leaderboard (CSV)",
                lb_df.to_csv(index=False),
                file_name=f"f1_{year}_driver_elo.csv",
                mime="text/csv",
                key=f"elo_csv_{year}",
            )

            # ── Driver Skill vs Car Performance Scatter ───────────────────
            st.markdown('<div class="section-header">Driver Skill vs Car Performance</div>', unsafe_allow_html=True)
            fig_sc = go.Figure()
            for _, r in lb_df.iterrows():
                c = r["team_colour"] or driver_color(r["team_name"])
                wdc_txt = f"WDC #{int(r['wdc_rank'])}" if pd.notna(r["wdc_rank"]) else "WDC —"
                fig_sc.add_trace(go.Scatter(
                    x=[r["car_elo"]],
                    y=[r["driver_elo"]],
                    mode="markers+text",
                    text=[r["acronym"]],
                    textposition="top center",
                    textfont=dict(size=10, color="#e8e8e8"),
                    marker=dict(size=12, color=c, line=dict(width=1.2, color="#111")),
                    name=r["team_name"],
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{r['acronym']}</b> ({r['team_name']})<br>"
                        f"Driver Elo: {r['driver_elo']:.1f} (Rank #{int(r['elo_rank'])})<br>"
                        f"Car Elo: {r['car_elo']:.1f}<br>"
                        f"{wdc_txt} | Race H2H: {r['race_h2h']} | Quali H2H: {r['qual_h2h']}<br>"
                        f"Avg Pos vs Car Exp: {r['avg_pos_vs_car']:+.2f}<extra></extra>"
                    ),
                ))
            fig_sc.add_hline(y=1500, line_dash="dot", line_color="#444")
            fig_sc.add_vline(x=1500, line_dash="dot", line_color="#444")
            x_min = float(lb_df["car_elo"].min()) - 40
            x_max = float(lb_df["car_elo"].max()) + 40
            y_min = float(lb_df["driver_elo"].min()) - 25
            y_max = float(lb_df["driver_elo"].max()) + 30
            fig_sc.add_annotation(x=x_min + 10, y=y_max - 5, text="⬆ Outperforming Car",
                                  showarrow=False, xanchor="left", font=dict(size=11, color="#4fff88"))
            fig_sc.add_annotation(x=x_max - 10, y=y_max - 5, text="⭐ Elite Driver + Top Car",
                                  showarrow=False, xanchor="right", font=dict(size=11, color="#ffcc00"))
            fig_sc.add_annotation(x=x_max - 10, y=y_min + 5, text="⬇ Car Carrying Driver",
                                  showarrow=False, xanchor="right", font=dict(size=11, color="#ff6666"))
            fig_sc.update_layout(
                template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                font=dict(family="Exo 2", color="#ccc"),
                xaxis=dict(title="Car Elo (Constructor Pace)", range=[x_min, x_max], gridcolor="#222"),
                yaxis=dict(title="Driver Elo (Car-Adjusted Skill)", range=[y_min, y_max], gridcolor="#222"),
                height=460, margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_sc, use_container_width=True)

            # ── Elo Progression Charts ────────────────────────────────────
            st.markdown('<div class="section-header">Season Elo Progression</div>', unsafe_allow_html=True)
            ep1, ep2 = st.columns(2)
            with ep1:
                if not drv_hist.empty:
                    all_elo_acrs = lb_df["acronym"].tolist()
                    default_elo_acrs = all_elo_acrs[:8]
                    sel_elo_acrs = st.multiselect(
                        "Drivers to plot",
                        options=all_elo_acrs,
                        default=default_elo_acrs,
                        key=f"elo_prog_drvs_{year}",
                    )
                    fig_de = go.Figure()
                    for acr in sel_elo_acrs:
                        sub = drv_hist[drv_hist["acronym"] == acr].sort_values("round_num")
                        if sub.empty:
                            continue
                        c = sub["team_colour"].iloc[-1] or driver_color(sub["team_name"].iloc[-1])
                        fig_de.add_trace(go.Scatter(
                            x=sub["round_label"], y=sub["driver_elo"],
                            mode="lines+markers", name=acr,
                            line=dict(color=c, width=2.2), marker=dict(size=4),
                            hovertemplate=f"<b>{acr}</b> %{{x}}: %{{y:.1f}}<extra></extra>",
                        ))
                    fig_de.add_hline(y=1500, line_dash="dot", line_color="#444")
                    elo_round_order = [f"R{r}" for r in sorted(drv_hist["round_num"].unique())]
                    fig_de.update_layout(
                        title=dict(text="Driver Elo Over Season", font=dict(size=13, color="#ccc")),
                        template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                        font=dict(family="Exo 2", color="#ccc"),
                        xaxis=dict(title="Round", gridcolor="#222",
                                   categoryorder="array", categoryarray=elo_round_order),
                        yaxis=dict(title="Driver Elo", gridcolor="#222"),
                        legend=dict(bgcolor="#0d0d0f", bordercolor="#333", borderwidth=1),
                        hovermode="x unified", height=400, margin=dict(l=10, r=10, t=35, b=10),
                    )
                    st.plotly_chart(fig_de, use_container_width=True)

            with ep2:
                if not car_hist.empty:
                    fig_ce = go.Figure()
                    for tname in car_df["team_name"].tolist():
                        sub = car_hist[car_hist["team_name"] == tname].sort_values("round_num")
                        if sub.empty:
                            continue
                        c = sub["team_colour"].iloc[-1] or driver_color(tname)
                        fig_ce.add_trace(go.Scatter(
                            x=sub["round_label"], y=sub["car_elo"],
                            mode="lines+markers", name=tname,
                            line=dict(color=c, width=2.2), marker=dict(size=4),
                            hovertemplate=f"<b>{tname}</b> %{{x}}: %{{y:.1f}}<extra></extra>",
                        ))
                    fig_ce.add_hline(y=1500, line_dash="dot", line_color="#444")
                    car_round_order = [f"R{r}" for r in sorted(car_hist["round_num"].unique())]
                    fig_ce.update_layout(
                        title=dict(text="Car Elo Over Season (Constructor Pace)", font=dict(size=13, color="#ccc")),
                        template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                        font=dict(family="Exo 2", color="#ccc"),
                        xaxis=dict(title="Round", gridcolor="#222",
                                   categoryorder="array", categoryarray=car_round_order),
                        yaxis=dict(title="Car Elo", gridcolor="#222"),
                        legend=dict(bgcolor="#0d0d0f", bordercolor="#333", borderwidth=1),
                        hovermode="x unified", height=400, margin=dict(l=10, r=10, t=35, b=10),
                    )
                    st.plotly_chart(fig_ce, use_container_width=True)

            with st.expander("ℹ️ How Car-Adjusted Driver Elo Works"):
                st.markdown("""
- **Joint Driver + Car Model:** Every driver starts at **1500** Driver Elo, and each constructor has a separate **Car Elo** (baseline **1500**). A driver's expected pairwise performance against the grid uses their combined package rating `Driver Elo + (Car Elo − 1500)`.
- **Teammate Cancellation:** Between teammates, `Car Elo` cancels out identically — so beating your teammate is pure driver skill.
- **Rewarding Outperformance:** In each session, the team's average residual updates **Car Elo** (capturing car pace & upgrades), while each driver's **Driver Elo** updates from both their teammate-relative margin (65%) and their car-adjusted grid outperformance (35%). A driver in a midfield or backmarker car who consistently beats their teammate and finishes ahead of their car's expected position climbs the leaderboard.
- **Two-Pass Car Prior:** Pass 1 estimates each constructor's opening baseline so early rounds (R1–R6) do not leak raw car speed into Driver Elo. Pass 2 then runs chronologically from 1500 for every driver.
- **DNFs:** Mechanical/unclassified DNFs are excluded by default so reliability issues do not unfairly tank Driver Elo (toggle *Count DNFs as losses* above to include them).
                """)

# ── Stop session-comparison tabs cleanly if no drivers or raw laps loaded ─────
if selected_drivers.empty or not all_laps:
    _session_msg = ("Select at least one driver in the sidebar to view session analysis."
                    if selected_drivers.empty else "No lap data found for the selected drivers in this session.")
    for _t in (tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9):
        with _t:
            st.info(_session_msg)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — LAP TIMES
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Lap Time Evolution</div>', unsafe_allow_html=True)

    # ── Weather overlay option ────────────────────────────────────────────
    weather_df = get_weather(session_key)
    show_weather = st.checkbox("Overlay track temperature", value=False) \
                  if not weather_df.empty else False

    fig = go.Figure()

    if show_weather and not weather_df.empty:
        weather_df["date"] = pd.to_datetime(weather_df["date"], format="ISO8601", utc=True)
        weather_df["track_temperature"] = pd.to_numeric(weather_df["track_temperature"], errors="coerce")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.75, 0.25], vertical_spacing=0.05)
        use_subplots = True
    else:
        use_subplots = False

    for _, drv in selected_drivers.iterrows():
        dl   = laps_df[laps_df["acronym"] == drv.get("name_acronym")].copy()
        if dl.empty: continue
        color   = drv_color_str(drv)
        acronym = drv.get("name_acronym","???")
        hover   = dl.apply(lambda r:
            f"<b>{acronym}</b> — Lap {int(r.get('lap_number',0))}<br>"
            f"Time: {fmt_time(r['lap_duration'])}<br>"
            f"S1:{fmt_time(r.get('duration_sector_1'))} S2:{fmt_time(r.get('duration_sector_2'))} S3:{fmt_time(r.get('duration_sector_3'))}<br>"
            f"Tyre: {r.get('compound','?')}", axis=1)

        scatter_kwargs = dict(
            x=dl["lap_number"], y=dl["lap_duration"],
            mode="lines+markers", name=acronym,
            line=dict(color=color, width=2),
            marker=dict(size=7,
                        color=[COMPOUND_COLORS.get(c,"#888") for c in dl.get("compound",["UNKNOWN"]*len(dl))],
                        line=dict(color=color, width=1.5)),
            hovertemplate=hover+"<extra></extra>",
        )
        if use_subplots:
            fig.add_trace(go.Scatter(**scatter_kwargs), row=1, col=1)
        else:
            fig.add_trace(go.Scatter(**scatter_kwargs))

    if use_subplots and not weather_df.empty:
        fig.add_trace(go.Scatter(
            x=weather_df["date"], y=weather_df["track_temperature"],
            mode="lines", name="Track Temp (°C)",
            line=dict(color="#ff8800", width=1.5, dash="dot"),
            hovertemplate="Track: %{y:.1f}°C<extra></extra>",
        ), row=2, col=1)
        fig.update_yaxes(title_text="Lap Time (s)", row=1, col=1)
        fig.update_yaxes(title_text="°C", gridcolor="#222", row=2, col=1)

    _dark = dict(template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                 font=dict(family="Exo 2",color="#ccc"),
                 legend=dict(bgcolor="#0d0d0f",bordercolor="#333",borderwidth=1),
                 hovermode="x unified", height=460, margin=dict(l=10,r=10,t=20,b=10))
    fig.update_layout(**_dark)
    fig.update_xaxes(gridcolor="#222", zeroline=False)
    fig.update_yaxes(gridcolor="#222", zeroline=False)
    st.plotly_chart(fig, use_container_width=True)

    # ── Consistency stats ─────────────────────────────────────────────────
    st.markdown('<div class="section-header">Lap Time Consistency</div>', unsafe_allow_html=True)
    st.caption("Excludes outliers >107% of median. Lower std dev = more consistent.")
    stat_cols = st.columns(len(selected_drivers))
    for i, (_, drv) in enumerate(selected_drivers.iterrows()):
        dl = laps_df[laps_df["acronym"] == drv.get("name_acronym")].copy()
        color = drv_color_str(drv)
        if dl.empty or "lap_duration" not in dl.columns:
            continue
        times = dl["lap_duration"].dropna()
        median = times.median()
        clean  = times[times <= median * 1.07]
        std    = clean.std()
        best   = clean.min()
        worst  = clean.max()
        spread = worst - best
        # Consistency score: 100 = perfectly consistent, lower = more spread
        score  = max(0, 100 - (std / median * 1000)) if median > 0 else 0
        with stat_cols[i]:
            st.markdown(f"""
            <div class='metric-card' style='border-top:3px solid {color};'>
              <div style='font-size:15px;font-weight:900;color:{color};'>{drv.get('name_acronym','?')}</div>
              <div style='margin-top:8px;'>
                <div class='metric-label'>Consistency Score</div>
                <div class='metric-value' style='font-size:22px;color:{"#4fff88" if score>80 else "#ffcc00" if score>60 else "#ff6666"};'>{score:.0f}</div>
              </div>
              <div style='display:flex;justify-content:space-around;margin-top:8px;font-size:11px;color:#888;'>
                <div>σ <span style='color:#ccc;font-family:monospace;'>{std:.3f}s</span></div>
                <div>Spread <span style='color:#ccc;font-family:monospace;'>{spread:.3f}s</span></div>
                <div>N <span style='color:#ccc;font-family:monospace;'>{len(clean)}</span></div>
              </div>
            </div>""", unsafe_allow_html=True)

    # Tyre legend
    if show_tyre:
        st.markdown('<div class="section-header" style="margin-top:12px;">Tyre Legend</div>', unsafe_allow_html=True)
        lcols = st.columns(5)
        for ci, (compound, ccolor) in enumerate([c for c in COMPOUND_COLORS.items() if c[0] != "UNKNOWN"]):
            with lcols[ci]:
                st.markdown(f"<div style='text-align:center;'><span style='background:{ccolor};color:#000;padding:3px 10px;border-radius:3px;font-size:11px;font-weight:700;'>{compound}</span></div>", unsafe_allow_html=True)

    # ── Export ────────────────────────────────────────────────────────────
    export_cols = ["acronym","lap_number","lap_duration","duration_sector_1","duration_sector_2","duration_sector_3","compound"]
    export_df   = laps_df[[c for c in export_cols if c in laps_df.columns]].copy()
    st.download_button("⬇️ Export lap data (CSV)", export_df.to_csv(index=False),
                       file_name=f"f1_laps_{session_key}.csv", mime="text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SECTOR BREAKDOWN
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Best Sector Times Comparison</div>', unsafe_allow_html=True)
    fig2 = go.Figure()
    for _, drv in selected_drivers.iterrows():
        dl    = laps_df[laps_df["acronym"] == drv.get("name_acronym")]
        color = drv_color_str(drv)
        bests = [dl[s].min() if s in dl.columns else None for s in sectors]
        fig2.add_trace(go.Bar(name=drv.get("name_acronym","?"), x=sector_labels, y=bests,
                              marker_color=color, marker_line=dict(color="#000",width=1),
                              hovertemplate="<b>%{fullData.name}</b> — %{x}<br>%{y:.3f}s<extra></extra>"))
    fig2.update_layout(template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                       barmode="group", height=400,
                       xaxis=dict(gridcolor="#222"), yaxis=dict(title="Best Sector Time (s)",gridcolor="#222",tickformat=".3f"),
                       legend=dict(bgcolor="#0d0d0f",bordercolor="#333",borderwidth=1),
                       margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-header">Sector Composition Per Lap</div>', unsafe_allow_html=True)
    drv_pick = st.selectbox("Driver", selected_drivers["name_acronym"].tolist(), key="stacked_drv")
    dl_pick  = laps_df[laps_df["acronym"] == drv_pick]
    if not dl_pick.empty:
        fig3 = go.Figure()
        for s, label, c in zip(sectors, sector_labels, ["#e10600","#ff8c00","#ffd700"]):
            if s in dl_pick.columns:
                fig3.add_trace(go.Bar(name=label, x=dl_pick["lap_number"], y=dl_pick[s],
                                      marker_color=c,
                                      hovertemplate=f"<b>{label}</b> Lap %{{x}}<br>%{{y:.3f}}s<extra></extra>"))
        fig3.update_layout(template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                           barmode="stack", height=380,
                           xaxis=dict(title="Lap",gridcolor="#222"),
                           yaxis=dict(title="Time (s)",gridcolor="#222"),
                           margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — SECTOR DELTA
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Sector Delta vs Reference Driver</div>', unsafe_allow_html=True)
    ref_driver = st.selectbox("Reference Driver", selected_drivers["name_acronym"].tolist(), key="ref_driver")
    ref_laps   = laps_df[laps_df["acronym"] == ref_driver].copy()

    if ref_laps.empty:
        st.warning("No laps for reference driver.")
    else:
        for sector, label in zip(sectors, sector_labels):
            if sector not in laps_df.columns: continue
            st.markdown(f"**{label}**")
            fig_d = go.Figure()
            ref_per_lap = ref_laps.set_index("lap_number")[sector]
            for _, drv in selected_drivers.iterrows():
                acr = drv.get("name_acronym")
                if acr == ref_driver: continue
                dl  = laps_df[laps_df["acronym"] == acr].copy()
                if dl.empty: continue
                color = drv_color_str(drv)
                dl    = dl.set_index("lap_number")
                common = dl.index.intersection(ref_per_lap.index)
                delta  = dl.loc[common, sector] - ref_per_lap.loc[common]
                fig_d.add_trace(go.Scatter(x=common, y=delta, mode="lines+markers",
                                           name=f"{acr} vs {ref_driver}",
                                           line=dict(color=color,width=2), marker=dict(size=5,color=color),
                                           hovertemplate=f"<b>{acr}</b> Lap %{{x}}<br>Delta: %{{y:.3f}}s<extra></extra>"))
            fig_d.add_hline(y=0, line_dash="dash", line_color="#555", line_width=1)
            fig_d.update_layout(template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                                xaxis=dict(title="Lap",gridcolor="#222"),
                                yaxis=dict(title=f"Δ vs {ref_driver} (s)",gridcolor="#222",tickformat="+.3f"),
                                legend=dict(bgcolor="#0d0d0f",bordercolor="#333",borderwidth=1),
                                height=280, margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig_d, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — TRACK TELEMETRY
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Track Map — Telemetry Overlay</div>', unsafe_allow_html=True)

    if not TELEMETRY_AVAILABLE:
        st.error("telemetry.py not found in the same folder as app.py.")
    else:
        from telemetry import build_fastest_driver_map, make_channel_map, make_telemetry_traces
        if DATA_LAYER_AVAILABLE:
            from data_layer import (get_track_outline, get_multi_driver_telemetry,
                                    get_delta_to_ref, get_qual_best_telemetry,
                                    get_qual_segments)

        # ── Source badge ──────────────────────────────────────────────────
        if fastf1_available(year, meeting_location, session_type):
            st.success("⚡ FastF1 active — distance-aligned 240 Hz telemetry")
        else:
            st.info("📡 OpenF1 telemetry active — GPS & car data (distance-aligned in meters)")

        is_qual = SESSION_LAP_COUNTS.get(session_type, "medium") == "low"

        # ── Q segment selector (qual sessions only) ───────────────────────
        if is_qual and DATA_LAYER_AVAILABLE and fastf1_available(year, meeting_location, "Qualifying"):
            avail_segs = get_qual_segments(year, meeting_location)
            q_seg_sel  = st.radio("Q Segment", avail_segs, horizontal=True, key="q_seg")
        else:
            q_seg_sel = None

        map_mode = st.radio("Map mode",
                            ["🏆 Fastest Driver", "📡 Single Driver Channel"],
                            horizontal=True, key="map_mode")

        tc1, tc2 = st.columns([3, 2])
        with tc1:
            if is_qual and q_seg_sel:
                st.caption(f"Using each driver's best {q_seg_sel} lap")
                selected_lap = None
            else:
                all_lap_nums = sorted(laps_df["lap_number"].dropna().astype(int).unique().tolist())
                vl = laps_df[laps_df["lap_duration"].notna() & (laps_df["lap_duration"] > 0)]
                best_overall_lap = (int(vl.loc[vl["lap_duration"].idxmin(), "lap_number"])
                                    if not vl.empty else (all_lap_nums[0] if all_lap_nums else 1))
                default_lap_idx  = all_lap_nums.index(best_overall_lap) if best_overall_lap in all_lap_nums else 0
                selected_lap = st.selectbox(
                    "Lap", all_lap_nums, index=default_lap_idx,
                    format_func=lambda n: f"Lap {n}" + (" ★ fastest" if n == best_overall_lap else ""),
                    key="tel_lap")
        with tc2:
            ref_outline_driver = st.selectbox("Track outline reference driver",
                                              selected_drivers["name_acronym"].tolist(),
                                              key="ref_outline_driver")

        if map_mode == "📡 Single Driver Channel":
            sc1, sc2 = st.columns(2)
            with sc1:
                single_drv_name = st.selectbox("Driver", selected_drivers["name_acronym"].tolist(), key="single_drv")
            with sc2:
                channel_opts  = {"Throttle %": "throttle", "Brake": "brake", "Speed": "speed", "Gear": "n_gear"}
                channel_label = st.selectbox("Channel", list(channel_opts.keys()), key="channel")
                channel       = channel_opts[channel_label]
        else:
            single_drv_name = selected_drivers["name_acronym"].iloc[0]
            channel = "speed"

        drv_colors_fetched = {r.get("name_acronym"): drv_color_str(r) for _, r in selected_drivers.iterrows()}
        ref_drv_row = selected_drivers[selected_drivers["name_acronym"] == ref_outline_driver].iloc[0]
        ref_drv_num = int(ref_drv_row["driver_number"])

        # ── Track outline ─────────────────────────────────────────────────
        @st.cache_data(ttl=3600, show_spinner=False)
        def _cached_outline(yr, rnd, sname, s_key, d_num, _h):
            if DATA_LAYER_AVAILABLE:
                x, y, src = get_track_outline(yr, rnd, sname, s_key, d_num, laps_df)
                return x, y, src
            from telemetry import extract_track_outline
            x, y = extract_track_outline(s_key, d_num, laps_df)
            return x, y, "openf1"

        with st.spinner("Building track outline…"):
            track_x, track_y, outline_src = _cached_outline(
                year, meeting_location, session_type, session_key, ref_drv_num, len(laps_df))
        if len(track_x) == 0:
            st.warning(f"No location data for {ref_outline_driver}.")

        # ── Telemetry fetch ───────────────────────────────────────────────
        import json as _json
        drv_list_json = _json.dumps([
            {"acronym": r.get("name_acronym"), "driver_number": int(r["driver_number"]),
             "team_colour": str(r.get("team_colour", "fff"))}
            for _, r in selected_drivers.iterrows()
        ])

        @st.cache_data(ttl=3600, show_spinner=False)
        def _fetch_qual_tel(yr, rnd, s_key, seg, drv_json, _h):
            import json as _j
            result = {}
            for drv in _j.loads(drv_json):
                tel, lap_t, lap_num = get_qual_best_telemetry(
                    drv["acronym"], seg, yr, rnd,
                    s_key, drv["driver_number"], laps_df)
                if not tel.empty:
                    tel = tel.copy()
                    tel["_lap_time"] = lap_t
                    tel["_lap_num"]  = lap_num
                    result[drv["acronym"]] = tel
            return result

        @st.cache_data(ttl=3600, show_spinner=False)
        def _fetch_lap_tel(yr, rnd, sname, s_key, lap_num, drv_json, _h):
            import json as _j
            if DATA_LAYER_AVAILABLE:
                return get_multi_driver_telemetry(
                    drivers=_j.loads(drv_json), lap_number=lap_num,
                    year=yr, gp=rnd, session_name=sname,
                    session_key=s_key, laps_df=laps_df)
            from telemetry import fetch_lap_telemetry
            result = {}
            for drv in _j.loads(drv_json):
                td = fetch_lap_telemetry(s_key, drv["driver_number"], lap_num, laps_df)
                if not td.empty:
                    td["source"] = "openf1"
                    _xv = pd.to_numeric(td.get("x", pd.Series(dtype=float)), errors="coerce").ffill().bfill().fillna(0).values
                    _yv = pd.to_numeric(td.get("y", pd.Series(dtype=float)), errors="coerce").ffill().bfill().fillna(0).values
                    if len(_xv) > 0:
                        _dx = np.diff(_xv, prepend=_xv[0])
                        _dy = np.diff(_yv, prepend=_yv[0])
                        td["distance"] = np.cumsum(np.sqrt(_dx**2 + _dy**2)) / 10.0
                    else:
                        td["distance"] = np.array([], dtype=float)
                    result[drv["acronym"]] = td
            return result

        with st.spinner("Fetching telemetry…"):
            if is_qual and q_seg_sel and DATA_LAYER_AVAILABLE:
                tel_dict = _fetch_qual_tel(year, meeting_location, session_key,
                                           q_seg_sel, drv_list_json, len(laps_df))
            else:
                tel_dict = _fetch_lap_tel(year, meeting_location, session_type,
                                          session_key, selected_lap,
                                          drv_list_json, len(laps_df))

        if not tel_dict:
            st.warning("No telemetry data. Try a different lap or segment.")
        else:
            def _mini(label, val):
                return (f"<div class='metric-card'><div class='metric-label'>{label}</div>"
                        f"<div class='metric-value' style='font-size:15px;'>{val}</div></div>")

            def _clean(td):
                return td.drop(columns=[c for c in ["_lap_time","_lap_num"] if c in td.columns])

            clean_tel = {acr: _clean(td) for acr, td in tel_dict.items()}

            mc = st.columns(len(tel_dict) + 1)
            seg_label = q_seg_sel if (is_qual and q_seg_sel) else f"Lap {selected_lap}"
            mc[0].markdown(_mini("Segment", seg_label), unsafe_allow_html=True)
            for ci, (acr, td) in enumerate(tel_dict.items()):
                c   = drv_colors_fetched.get(acr, "#fff")
                src = td["source"].iloc[0] if "source" in td.columns else "openf1"
                src_badge = "🟢 FF1" if src == "fastf1" else "🔵 OF1"
                if "_lap_time" in td.columns and td["_lap_time"].iloc[0] is not None:
                    lt      = fmt_time(td["_lap_time"].iloc[0])
                    lap_lbl = f"Lap {int(td['_lap_num'].iloc[0])}" if "_lap_num" in td.columns else ""
                else:
                    dlr     = laps_df[(laps_df["acronym"]==acr)&(laps_df["lap_number"]==selected_lap)]
                    lt      = fmt_time(dlr["lap_duration"].values[0]) if not dlr.empty else "—"
                    lap_lbl = ""
                mc[ci+1].markdown(
                    f"<div class='metric-card' style='border-top:3px solid {c};'>"
                    f"<div class='metric-label' style='color:{c};'>{acr} "
                    f"<span style='font-size:9px;color:#555;'>{src_badge}</span></div>"
                    f"<div class='metric-value' style='font-size:15px;'>{lt}</div>"
                    f"<div style='font-size:10px;color:#555;'>{lap_lbl} · {len(td)} samples</div></div>",
                    unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            if map_mode == "🏆 Fastest Driver":
                map_fig = build_fastest_driver_map(clean_tel, drv_colors_fetched, track_x, track_y)
            else:
                map_fig = make_channel_map(clean_tel.get(single_drv_name, pd.DataFrame()),
                                           channel, single_drv_name,
                                           drv_colors_fetched.get(single_drv_name, "#fff"),
                                           track_x, track_y)

            st.caption("🖱️ Click a point on the map to pin a crosshair on the telemetry traces.")
            map_event = st.plotly_chart(map_fig, use_container_width=True,
                                        on_select="rerun", key="map_click")

            pinned_x = {}
            if map_event and map_event.selection and map_event.selection.get("points"):
                pt = map_event.selection["points"][0]
                cx, cy = pt.get("x"), pt.get("y")
                if cx is not None and cy is not None:
                    for acr, td in clean_tel.items():
                        if "x" not in td.columns or "y" not in td.columns: continue
                        _dx = pd.to_numeric(td["x"], errors="coerce").values
                        _dy = pd.to_numeric(td["y"], errors="coerce").values
                        valid = ~(np.isnan(_dx) | np.isnan(_dy))
                        if not valid.any(): continue
                        nn = int(np.where(valid)[0][np.argmin((_dx[valid]-cx)**2 + (_dy[valid]-cy)**2)])
                        pinned_x[acr] = float(td["distance"].iloc[nn]) if "distance" in td.columns else nn

            st.markdown('<div class="section-header">Throttle · Brake · Speed · Gear</div>', unsafe_allow_html=True)
            traces_fig = make_telemetry_traces(clean_tel, drv_colors_fetched)
            for acr, x_val in pinned_x.items():
                col = drv_colors_fetched.get(acr, "#fff")
                traces_fig.add_vline(x=x_val, line=dict(color=col, width=1.5, dash="dash"),
                                     annotation_text=acr, annotation_position="top",
                                     annotation_font=dict(color=col, size=10))
            st.plotly_chart(traces_fig, use_container_width=True)

            if DATA_LAYER_AVAILABLE and len(clean_tel) >= 2:
                st.markdown('<div class="section-header">⏱ Time Delta by Distance</div>', unsafe_allow_html=True)
                ref_acr   = st.selectbox("Reference driver", list(clean_tel.keys()), key="delta_ref")
                delta_fig = go.Figure()
                for acr, td in clean_tel.items():
                    if acr == ref_acr: continue
                    color    = drv_colors_fetched.get(acr, "#fff")
                    delta_df = get_delta_to_ref(ref_acr, acr, clean_tel[ref_acr], td)
                    if delta_df.empty: continue
                    delta_fig.add_trace(go.Scatter(
                        x=delta_df["distance"], y=delta_df["delta"],
                        mode="lines", name=f"{acr} vs {ref_acr}",
                        line=dict(color=color, width=2),
                        hovertemplate=f"<b>{acr}</b> %{{x:.0f}}m → %{{y:+.3f}}s<extra></extra>",
                    ))
                if delta_fig.data:
                    delta_fig.add_hline(y=0, line_dash="dot", line_color="#555")
                    delta_fig.update_layout(
                        template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                        xaxis=dict(title="Distance (m)", gridcolor="#222"),
                        yaxis=dict(title=f"Δ vs {ref_acr} (s)", gridcolor="#222", tickformat="+.3f"),
                        legend=dict(bgcolor="#0d0d0f", bordercolor="#333", borderwidth=1),
                        height=260, margin=dict(l=10,r=10,t=10,b=10), hovermode="x unified")
                    st.plotly_chart(delta_fig, use_container_width=True)


# TAB 5 — RACE POSITION
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">Race Position Over Time</div>', unsafe_allow_html=True)

    if "race" not in session_type.lower():
        st.info("Position data is most meaningful for Race sessions. Switch to Race in the sidebar for the full chart.")

    pos_df = get_position(session_key)
    if pos_df.empty:
        st.warning("No position data available for this session.")
    else:
        pos_df["date"]     = pd.to_datetime(pos_df["date"], format="ISO8601", utc=True)
        pos_df["position"] = pd.to_numeric(pos_df["position"], errors="coerce")
        pos_df["driver_number"] = pd.to_numeric(pos_df["driver_number"], errors="coerce")

        # Map driver numbers to acronyms
        drv_map = {int(r["driver_number"]): r.get("name_acronym","?") for _,r in drivers_df.iterrows()}
        pos_df["acronym"] = pos_df["driver_number"].map(drv_map)

        # Filter to selected drivers only
        selected_acronyms = selected_drivers["name_acronym"].tolist()
        pos_filt = pos_df[pos_df["acronym"].isin(selected_acronyms)].copy()

        if pos_filt.empty:
            st.warning("No position data for selected drivers.")
        else:
            fig_pos = go.Figure()

            # Lap-number proxy: bin position changes by lap using laps_df date_start
            # Build a lap->time mapping for x-axis labels
            lap_times_map = {}
            if "date_start" in laps_df.columns:
                lt = laps_df[["lap_number","date_start","acronym"]].dropna()
                for _,r in lt.iterrows():
                    key = (r["acronym"], int(r["lap_number"]))
                    lap_times_map[key] = pd.to_datetime(r["date_start"], format="ISO8601", utc=True)

            for _, drv in selected_drivers.iterrows():
                acr   = drv.get("name_acronym")
                color = drv_color_str(drv)
                dp    = pos_filt[pos_filt["acronym"]==acr].sort_values("date")
                if dp.empty: continue

                fig_pos.add_trace(go.Scatter(
                    x=dp["date"], y=dp["position"],
                    mode="lines", name=acr,
                    line=dict(color=color, width=2.5, shape="hv"),
                    hovertemplate=f"<b>{acr}</b><br>P%{{y}}<extra></extra>",
                ))

            max_pos = max(22, int(pos_df["position"].max()) if pos_df["position"].notna().any() else 22)
            fig_pos.update_yaxes(range=[max_pos + 0.5, 0.5], title="Position",
                                 tickvals=list(range(1, max_pos + 1)), gridcolor="#222")
            fig_pos.update_xaxes(title="Time", gridcolor="#222")
            fig_pos.update_layout(
                template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                font=dict(family="Exo 2",color="#ccc"),
                legend=dict(bgcolor="#0d0d0f",bordercolor="#333",borderwidth=1),
                height=480, margin=dict(l=10,r=10,t=20,b=10),
                hovermode="x unified",
            )
            st.plotly_chart(fig_pos, use_container_width=True)
            st.download_button("⬇️ Export position data (CSV)",
                               pos_filt.to_csv(index=False),
                               file_name=f"f1_position_{session_key}.csv", mime="text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — TYRE STRATEGY
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-header">Tyre Stint Strategy</div>', unsafe_allow_html=True)

    stints_full = get_stints(session_key)
    if stints_full.empty:
        st.warning("No stint data available for this session.")
    else:
        stints_full["driver_number"] = pd.to_numeric(stints_full["driver_number"], errors="coerce")
        stints_full["lap_start"]     = pd.to_numeric(stints_full["lap_start"], errors="coerce")
        stints_full["lap_end"]       = pd.to_numeric(stints_full["lap_end"], errors="coerce")

        drv_num_map = {int(r["driver_number"]): r.get("name_acronym","?") for _,r in drivers_df.iterrows()}
        stints_full["acronym"] = stints_full["driver_number"].map(drv_num_map)

        selected_acronyms = selected_drivers["name_acronym"].tolist()
        st_filt = stints_full[stints_full["acronym"].isin(selected_acronyms)].copy()

        if st_filt.empty:
            st.warning("No stint data for selected drivers.")
        else:
            fig_st = go.Figure()

            for yi, acr in enumerate(selected_acronyms):
                drv_stints = st_filt[st_filt["acronym"]==acr].sort_values("lap_start")
                if drv_stints.empty: continue

                for _, stint in drv_stints.iterrows():
                    compound = stint.get("compound","UNKNOWN")
                    lap_s    = float(stint.get("lap_start",0) or 0)
                    lap_e    = float(stint.get("lap_end",   lap_s+1) or lap_s+1)
                    age      = int(stint.get("tyre_age_at_start",0) or 0)
                    color    = COMPOUND_COLORS.get(compound,"#888")
                    bar_color = color if compound != "HARD" else "#dddddd"

                    fig_st.add_trace(go.Bar(
                        x=[lap_e - lap_s],
                        base=[lap_s],
                        y=[acr],
                        orientation="h",
                        marker_color=bar_color,
                        marker_line=dict(color="#000",width=1),
                        name=compound,
                        legendgroup=compound,
                        showlegend=compound not in [t.name for t in fig_st.data],
                        hovertemplate=(
                            f"<b>{acr}</b> — {compound}<br>"
                            f"Laps {int(lap_s)}–{int(lap_e)}<br>"
                            f"Stint length: {int(lap_e-lap_s)} laps<br>"
                            f"Tyre age at start: {age} laps<extra></extra>"
                        ),
                        text=compound[:1],
                        textposition="inside",
                        textfont=dict(color="#000",size=10,family="Exo 2"),
                        insidetextanchor="middle",
                    ))

            fig_st.update_layout(
                template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                font=dict(family="Exo 2",color="#ccc"),
                barmode="overlay",
                xaxis=dict(title="Lap Number", gridcolor="#222"),
                yaxis=dict(title="Driver", categoryorder="array",
                           categoryarray=list(reversed(selected_acronyms))),
                legend=dict(bgcolor="#0d0d0f",bordercolor="#333",borderwidth=1,
                            title="Compound"),
                height=max(280, len(selected_acronyms)*80),
                margin=dict(l=10,r=10,t=20,b=10),
            )
            st.plotly_chart(fig_st, use_container_width=True)

            # Pit stop summary
            pit_data = fetch("pit", session_key=session_key)
            if pit_data:
                pit_df = pd.DataFrame(pit_data)
                pit_df["driver_number"] = pd.to_numeric(pit_df["driver_number"], errors="coerce")
                pit_df["acronym"] = pit_df["driver_number"].map(drv_num_map)
                pit_filt = pit_df[pit_df["acronym"].isin(selected_acronyms)]
                if not pit_filt.empty:
                    st.markdown('<div class="section-header">Pit Stop Times</div>', unsafe_allow_html=True)
                    pit_cols = [c for c in ["acronym","lap_number","stop_duration","lane_duration","pit_duration"] if c in pit_filt.columns]
                    if "lane_duration" in pit_cols and "pit_duration" in pit_cols:
                        pit_cols.remove("pit_duration")
                    pit_display = pit_filt[pit_cols].copy().rename(columns={
                        "acronym": "Driver", "lap_number": "Lap",
                        "stop_duration": "Stop (s)", "lane_duration": "Lane (s)",
                        "pit_duration": "Pit (s)",
                    })
                    pit_display = pit_display.sort_values(["Driver","Lap"])
                    st.dataframe(pit_display, use_container_width=True, hide_index=True)

            st.download_button("⬇️ Export stint data (CSV)",
                               st_filt.to_csv(index=False),
                               file_name=f"f1_stints_{session_key}.csv", mime="text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 — TEAM RADIO
# ══════════════════════════════════════════════════════════════════════════════
with tab7:
    st.markdown('<div class="section-header">Team Radio Browser</div>', unsafe_allow_html=True)
    st.caption("Audio clips from selected drivers. Click ▶ to play in browser.")

    radio_driver = st.selectbox("Driver", selected_drivers["name_acronym"].tolist(), key="radio_drv")
    radio_drv_row = selected_drivers[selected_drivers["name_acronym"]==radio_driver].iloc[0]
    radio_drv_num = int(radio_drv_row["driver_number"])
    radio_color   = drv_color_str(radio_drv_row)

    radio_df = get_team_radio(session_key, radio_drv_num)

    if radio_df.empty:
        st.info(f"No team radio clips found for {radio_driver} in this session.")
    else:
        radio_df["date"] = pd.to_datetime(radio_df["date"], format="ISO8601", utc=True)
        radio_df = radio_df.sort_values("date").reset_index(drop=True)
        st.markdown(f"**{len(radio_df)} clips found for {radio_driver}**")

        # Try to match radio clip to lap number
        if "date_start" in laps_df.columns:
            drv_laps_radio = laps_df[laps_df["driver_number"]==radio_drv_num].copy()
            drv_laps_radio["date_start"] = pd.to_datetime(drv_laps_radio["date_start"], format="ISO8601", utc=True)
            drv_laps_radio = drv_laps_radio.sort_values("date_start")

        for _, clip in radio_df.iterrows():
            # Find approximate lap
            lap_label = ""
            if "date_start" in laps_df.columns and not drv_laps_radio.empty:
                past = drv_laps_radio[drv_laps_radio["date_start"] <= clip["date"]]
                if not past.empty:
                    lap_label = f"  ·  Lap {int(past.iloc[-1]['lap_number'])}"

            clip_time = clip["date"].strftime("%H:%M:%S UTC")
            url = clip.get("recording_url","")

            with st.container():
                st.markdown(f"""
                <div style='background:#16161e;border:1px solid #2a2a3d;border-left:3px solid {radio_color};
                            border-radius:6px;padding:10px 14px;margin-bottom:8px;'>
                  <span style='color:{radio_color};font-weight:700;font-size:13px;'>{radio_driver}</span>
                  <span style='color:#555;font-size:11px;margin-left:8px;'>{clip_time}{lap_label}</span>
                </div>
                """, unsafe_allow_html=True)
                if url:
                    st.audio(url, format="audio/mp3")
                else:
                    st.caption("_(no audio URL)_")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 8 — LAP TABLE
# ══════════════════════════════════════════════════════════════════════════════
with tab8:
    st.markdown('<div class="section-header">Full Lap Data</div>', unsafe_allow_html=True)
    display_cols = ["acronym","lap_number","lap_duration","duration_sector_1",
                    "duration_sector_2","duration_sector_3","compound"]
    avail_cols = [c for c in display_cols if c in laps_df.columns]
    raw_table = laps_df[avail_cols].copy().rename(columns={
        "acronym":"Driver","lap_number":"Lap","lap_duration":"Lap Time",
        "duration_sector_1":"S1","duration_sector_2":"S2",
        "duration_sector_3":"S3","compound":"Tyre",
    })

    fc, sc = st.columns(2)
    with fc:
        fd = st.multiselect("Filter driver", raw_table["Driver"].unique().tolist(),
                            default=raw_table["Driver"].unique().tolist())
    with sc:
        sort_options = [c for c in ["Lap","Lap Time","S1","S2","S3"] if c in raw_table.columns]
        sort_by = st.selectbox("Sort by", sort_options, index=0, key="sort_by")

    raw_table = raw_table[raw_table["Driver"].isin(fd)].sort_values(sort_by, na_position="last")
    table_df = raw_table.copy()
    for tc in ["Lap Time","S1","S2","S3"]:
        if tc in table_df.columns:
            table_df[tc] = table_df[tc].apply(fmt_time)

    st.dataframe(table_df, use_container_width=True, height=500, hide_index=True)
    st.download_button("⬇️ Export table (CSV)", table_df.to_csv(index=False),
                       file_name=f"f1_table_{session_key}.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 9 — CORNER ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab9:
    st.markdown('<div class="section-header">Corner Analysis</div>', unsafe_allow_html=True)

    if not DATA_LAYER_AVAILABLE:
        st.error("data_layer.py not found.")
    else:
        from data_layer import (get_qual_best_telemetry, get_qual_segments,
                                detect_corners, corner_stats, get_delta_to_ref,
                                get_track_outline)
        from telemetry import build_fastest_driver_map, make_channel_map

        is_qual_ca = SESSION_LAP_COUNTS.get(session_type, "medium") == "low"

        st.info(
            "Uses each driver's **fastest lap** in the selected session/segment. "
            "Corners detected via track curvature. "
            "Line overlay is indicative (±2m GPS accuracy); speed/delta data is exact."
        )

        # ── Segment + driver colour map ───────────────────────────────────
        ca_segs = get_qual_segments(year, meeting_location) if (is_qual_ca and fastf1_available(year, meeting_location, "Qualifying")) else ["Best"]
        ca_seg  = st.radio("Lap source", ca_segs, horizontal=True, key="ca_seg")
        drv_colors_ca = {r.get("name_acronym"): drv_color_str(r) for _, r in selected_drivers.iterrows()}

        # ── Fetch best lap telemetry per driver ───────────────────────────
        @st.cache_data(ttl=3600, show_spinner=False)
        def _ca_tel(yr, rnd, sname, s_key, seg, drv_json, _h):
            import json as _j
            result = {}
            for drv in _j.loads(drv_json):
                tel, lap_t, lap_num = get_qual_best_telemetry(
                    drv["acronym"], seg, yr, rnd,
                    s_key, drv["driver_number"], laps_df,
                    session_name=sname)
                if not tel.empty:
                    tel = tel.copy()
                    tel["_lap_time"] = lap_t
                    result[drv["acronym"]] = tel
            return result

        import json as _json2
        ca_drv_json = _json2.dumps([
            {"acronym": r.get("name_acronym"), "driver_number": int(r["driver_number"])}
            for _, r in selected_drivers.iterrows()
        ])

        with st.spinner("Fetching lap telemetry for corner analysis…"):
            ca_tel = _ca_tel(year, meeting_location, session_type, session_key, ca_seg, ca_drv_json, len(laps_df))

        # Strip helper cols
        ca_clean = {}
        for acr, td in ca_tel.items():
            ca_clean[acr] = td.drop(columns=[c for c in ["_lap_time","_lap_num"] if c in td.columns])

        if not ca_clean:
            st.warning("No telemetry loaded for this session. Try another session or driver.")
        else:
            # ── Detect corners from fastest driver's lap ───────────────────
            ref_drv_ca = list(ca_clean.keys())[0]
            ref_tel_ca = ca_clean[ref_drv_ca]

            @st.cache_data(ttl=3600, show_spinner=False)
            def _detect(s_key, ref_d, tel_len, _h):
                return detect_corners(ref_tel_ca)

            corners_df = _detect(session_key, ref_drv_ca, len(ref_tel_ca), len(laps_df))

            if corners_df.empty:
                st.warning("Could not detect corners from this telemetry. "
                           "Try a different session or driver.")
            else:

                # ── Lap time header strip ─────────────────────────────────────────
                lt_cols = st.columns(len(ca_tel))
                for ci, (acr, td) in enumerate(ca_tel.items()):
                    c   = drv_colors_ca.get(acr, "#fff")
                    lt  = fmt_time(td["_lap_time"].iloc[0]) if "_lap_time" in td.columns and td["_lap_time"].iloc[0] else "—"
                    lt_cols[ci].markdown(
                        f"<div class='metric-card' style='border-top:3px solid {c};'>"
                        f"<div class='metric-label' style='color:{c};'>{acr}</div>"
                        f"<div class='metric-value' style='font-size:16px;'>{lt}</div></div>",
                        unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Full-lap fastest-driver map ────────────────────────────────────
                st.markdown('<div class="section-header">Full Lap — Fastest Driver by Sector</div>', unsafe_allow_html=True)
                track_x_ca, track_y_ca, _ = get_track_outline(
                    year, meeting_location, session_type, session_key,
                    int(selected_drivers.iloc[0]["driver_number"]), laps_df)
                full_map = build_fastest_driver_map(ca_clean, drv_colors_ca, track_x_ca, track_y_ca)
                st.plotly_chart(full_map, use_container_width=True)

                # ── Corner summary table ──────────────────────────────────────────
                st.markdown('<div class="section-header">Corner-by-Corner Summary</div>', unsafe_allow_html=True)
                stats_df = corner_stats(ca_clean, corners_df)

                if not stats_df.empty:
                    # Pivot to wide: one row per corner, columns per driver
                    pivot = stats_df.pivot(index="corner_num", columns="driver",
                                           values=["apex_speed_kmh","brake_dist_before_apex_m",
                                                   "throttle_dist_after_apex_m","time_in_corner_s"])
                    pivot.columns = [f"{drv} {metric.replace('_',' ')}" for metric, drv in pivot.columns]
                    pivot = pivot.reset_index().rename(columns={"corner_num": "Corner"})

                    # Highlight fastest driver per corner (lowest time_in_corner_s)
                    st.dataframe(pivot, use_container_width=True, hide_index=True)

                    # Who was fastest through each corner
                    st.markdown('<div class="section-header">Corner Wins</div>', unsafe_allow_html=True)
                    win_cols = st.columns(min(6, len(corners_df)))
                    for ci, (_, corner) in enumerate(corners_df.iterrows()):
                        cnum = int(corner["corner_num"])
                        col_i = ci % len(win_cols)
                        corner_stats_row = stats_df[stats_df["corner_num"] == cnum]
                        if corner_stats_row.empty:
                            continue
                        fastest = corner_stats_row.loc[corner_stats_row["time_in_corner_s"].idxmin()]
                        fdrv    = fastest["driver"]
                        ftime   = fastest["time_in_corner_s"]
                        fcolor  = drv_colors_ca.get(fdrv, "#fff")
                        win_cols[col_i].markdown(
                            f"<div class='metric-card' style='border-top:2px solid {fcolor};margin-bottom:6px;'>"
                            f"<div class='metric-label'>T{cnum}</div>"
                            f"<div style='font-size:14px;font-weight:700;color:{fcolor};'>{fdrv}</div>"
                            f"<div style='font-size:10px;color:#555;'>{ftime:.3f}s</div></div>",
                            unsafe_allow_html=True)

                # ── Individual corner deep dive ────────────────────────────────────
                st.markdown('<div class="section-header">Individual Corner Deep Dive</div>', unsafe_allow_html=True)
                corner_nums  = corners_df["corner_num"].tolist()
                corner_labels = [f"T{n}  ({corners_df.loc[corners_df['corner_num']==n,'length_m'].values[0]:.0f}m)"
                                 for n in corner_nums]
                sel_corner_idx = st.selectbox("Corner", range(len(corner_nums)),
                                              format_func=lambda i: corner_labels[i],
                                              key=f"ca_corner_{session_key}_{ca_seg}_{ref_drv_ca}")
                corner_row = corners_df.iloc[sel_corner_idx]

                v_s    = float(corner_row["view_start"])
                v_e    = float(corner_row["view_end"])
                apex_d = float(corner_row["apex_dist"])

                # ── Zoomed map ────────────────────────────────────────────────────
                from plotly.subplots import make_subplots as _msp
                fig_corner = go.Figure()

                # Grey track background for this segment
                for acr, td in ca_clean.items():
                    if "x" not in td.columns or "distance" not in td.columns:
                        continue
                    mask = (td["distance"] >= v_s) & (td["distance"] <= v_e)
                    if not mask.any():
                        continue
                    color = drv_colors_ca.get(acr, "#fff")
                    # Background outline (first driver only)
                    if acr == list(ca_clean.keys())[0]:
                        fig_corner.add_trace(go.Scatter(
                            x=td.loc[mask,"x"], y=td.loc[mask,"y"],
                            mode="lines", line=dict(color="#2a2a35", width=22),
                            hoverinfo="skip", showlegend=False))

                    spd_seg = td.loc[mask,"speed"] if "speed" in td.columns else None
                    hover_corner = td.loc[mask].apply(
                        lambda r: f"<b>{acr}</b><br>Dist: {r['distance']:.0f}m<br>"
                                  f"Speed: {r.get('speed',0):.0f} km/h<br>"
                                  f"Throttle: {r.get('throttle',0):.0f}%<br>"
                                  f"Brake: {r.get('brake',0):.0f}%", axis=1
                    ).tolist()

                    fig_corner.add_trace(go.Scatter(
                        x=td.loc[mask,"x"], y=td.loc[mask,"y"],
                        mode="lines+markers",
                        line=dict(color=color, width=3),
                        marker=dict(
                            size=5,
                            color=td.loc[mask,"speed"] if spd_seg is not None else color,
                            colorscale="RdYlGn", showscale=False,
                            cmin=100, cmax=320,
                        ),
                        name=acr, text=hover_corner, hovertemplate="%{text}<extra></extra>",
                    ))

                # Apex markers
                for acr, td in ca_clean.items():
                    if "distance" not in td.columns: continue
                    apex_mask  = (td["distance"] - apex_d).abs()
                    closest    = apex_mask.idxmin()
                    color      = drv_colors_ca.get(acr, "#fff")
                    apex_speed = td.loc[closest,"speed"] if "speed" in td.columns else 0
                    fig_corner.add_trace(go.Scatter(
                        x=[td.loc[closest,"x"]], y=[td.loc[closest,"y"]],
                        mode="markers+text",
                        marker=dict(symbol="circle", size=12, color=color,
                                    line=dict(color="#000", width=2)),
                        text=[f"{acr}<br>{apex_speed:.0f}"],
                        textposition="top center",
                        textfont=dict(color=color, size=9),
                        hovertemplate=f"<b>{acr}</b> apex<br>{apex_speed:.0f} km/h<extra></extra>",
                        showlegend=False,
                    ))

                fig_corner.update_layout(
                    template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#0d0d0f",
                    xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
                    yaxis=dict(visible=False),
                    height=420, margin=dict(l=10,r=10,t=20,b=10),
                    legend=dict(bgcolor="rgba(13,13,15,0.85)", bordercolor="#333",
                                borderwidth=1, font=dict(size=12)),
                    title=dict(text=f"Turn {int(corner_row['corner_num'])}  ·  "
                                    f"{corner_row['length_m']:.0f}m  ·  "
                                    f"apex {corner_row['apex_dist']:.0f}m",
                               font=dict(color="#888", size=12)),
                )
                st.plotly_chart(fig_corner, use_container_width=True)

                # ── Speed / throttle / brake traces through the corner ─────────────
                from plotly.subplots import make_subplots as _msp2
                fig_traces = _msp2(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                                   subplot_titles=["Speed (km/h)", "Throttle (%)", "Brake"],
                                   row_heights=[0.45, 0.3, 0.25])

                for acr, td in ca_clean.items():
                    if "distance" not in td.columns: continue
                    mask  = (td["distance"] >= v_s) & (td["distance"] <= v_e)
                    if not mask.any(): continue
                    color = drv_colors_ca.get(acr, "#fff")
                    dist  = td.loc[mask,"distance"]

                    for row, ch in enumerate(["speed","throttle","brake"], 1):
                        if ch not in td.columns: continue
                        vals = td.loc[mask, ch]
                        fig_traces.add_trace(go.Scatter(
                            x=dist, y=vals, mode="lines", name=acr,
                            line=dict(color=color, width=2),
                            legendgroup=acr, showlegend=(row==1),
                            hovertemplate=f"<b>{acr}</b> {ch}: %{{y:.1f}}<extra></extra>",
                        ), row=row, col=1)

                # Mark apex distance
                fig_traces.add_vline(x=apex_d, line=dict(color="#888", width=1, dash="dot"),
                                     annotation_text="apex", annotation_font=dict(color="#888", size=9))

                for r in range(1,4):
                    fig_traces.update_xaxes(
                        gridcolor="#1e1e2a", zeroline=False,
                        showspikes=True, spikemode="across", spikesnap="cursor",
                        spikecolor="#aaa", spikethickness=1, row=r, col=1)
                    fig_traces.update_yaxes(gridcolor="#1e1e2a", zeroline=False, row=r, col=1)

                fig_traces.update_xaxes(title_text="Distance (m)", row=3, col=1)
                fig_traces.update_layout(
                    template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                    font=dict(family="Exo 2, sans-serif", color="#ccc", size=11),
                    height=480, margin=dict(l=10,r=10,t=30,b=10),
                    hovermode="x unified",
                    legend=dict(bgcolor="#0d0d0f", bordercolor="#333", borderwidth=1),
                )
                st.plotly_chart(fig_traces, use_container_width=True)

                # ── Delta time through the corner ──────────────────────────────────
                if len(ca_clean) >= 2:
                    st.markdown('<div class="section-header">⏱ Time Delta Through Corner</div>', unsafe_allow_html=True)
                    ref_ca    = st.selectbox("Reference driver (delta)", list(ca_clean.keys()), key="ca_delta_ref")
                    delta_fig = go.Figure()
                    for acr, td in ca_clean.items():
                        if acr == ref_ca: continue
                        color    = drv_colors_ca.get(acr, "#fff")
                        full_delta = get_delta_to_ref(ref_ca, acr, ca_clean[ref_ca], td)
                        if full_delta.empty: continue
                        # Clip to corner window
                        mask_d = (full_delta["distance"] >= v_s) & (full_delta["distance"] <= v_e)
                        seg    = full_delta[mask_d]
                        if seg.empty: continue
                        # Offset so delta=0 at corner entry
                        offset = seg["delta"].iloc[0]
                        delta_fig.add_trace(go.Scatter(
                            x=seg["distance"], y=seg["delta"] - offset,
                            mode="lines", name=f"{acr} vs {ref_ca}",
                            line=dict(color=color, width=2),
                            hovertemplate=f"<b>{acr}</b> %{{x:.0f}}m → %{{y:+.3f}}s<extra></extra>",
                        ))

                    if delta_fig.data:
                        delta_fig.add_vline(x=apex_d, line=dict(color="#888", width=1, dash="dot"),
                                            annotation_text="apex", annotation_font=dict(color="#888", size=9))
                        delta_fig.add_hline(y=0, line_dash="dot", line_color="#555")
                        delta_fig.update_layout(
                            template="plotly_dark", paper_bgcolor="#0d0d0f", plot_bgcolor="#13131a",
                            xaxis=dict(title="Distance (m)", gridcolor="#222"),
                            yaxis=dict(title=f"Δ vs {ref_ca} (s, zeroed at entry)", gridcolor="#222",
                                       tickformat="+.3f"),
                            legend=dict(bgcolor="#0d0d0f", bordercolor="#333", borderwidth=1),
                            height=240, margin=dict(l=10,r=10,t=10,b=10), hovermode="x unified")
                        st.plotly_chart(delta_fig, use_container_width=True)
                        st.caption("Delta zeroed at corner entry — positive = comp lost time vs reference through this corner.")


# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;color:#333;font-size:11px;letter-spacing:2px;padding:20px 0 10px 0;'>
  DATA FROM OPENF1.ORG · NOT AFFILIATED WITH FORMULA ONE · FOR PERSONAL USE
</div>
""", unsafe_allow_html=True)
