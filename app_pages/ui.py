"""Visual system for the Line Desk. Numbers come from committed outputs."""

from __future__ import annotations

import base64
from html import escape
from urllib.parse import quote
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

GOLD = "#E0B23A"
GOLD_BRIGHT = "#F6E3A4"
BLUE = "#3EE0FF"
MAGENTA = "#FF4D6D"
CREAM = "#F3EFE4"
MUTED = "#9A9488"
PANEL = "#101218"
GRID = "#2A2D36"

TIER_LABEL = {"strong": "STRONG", "play": "PLAY", "lean": "LEAN", "pass": "PASS", "": "NO LINE"}


def show(fragment: str) -> None:
    """Render HTML without Markdown turning indented tags into code."""
    st.html(fragment)


def inject_css() -> None:
    show(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&family=Share+Tech+Mono&display=swap');
html, body, [class*="css"] { font-family: "Barlow", "Segoe UI", sans-serif; }
.stApp {
  background:
    radial-gradient(980px 460px at -10% -20%, rgba(224,178,58,0.12), transparent 55%),
    radial-gradient(720px 380px at 110% -10%, rgba(62,224,255,0.07), transparent 48%),
    radial-gradient(640px 320px at 90% 110%, rgba(255,46,136,0.06), transparent 46%),
    #07080b;
  color: #f3efe4;
}
.block-container { padding-top: 0.6rem; max-width: 1180px; }
#MainMenu, footer, [data-testid="stToolbar"] { display: none; }
header[data-testid="stHeader"] { background: rgba(7,8,11,0.72); }
h1, h2, h3 { font-family: "Barlow Condensed", sans-serif; letter-spacing: 0.08em; font-weight: 600; }
.mast { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px;
  border-bottom: 1px solid rgba(224,178,58,0.35); padding: 0.2rem 0 0.85rem; margin-bottom: 0.8rem; }
.brand { font-family: "Barlow Condensed", sans-serif; font-weight: 600; letter-spacing: 0.32em;
  font-size: 1.85rem; color: #f6e3a4; line-height: 1; }
.tag { color: #9a9488; letter-spacing: 0.12em; text-transform: uppercase; font-size: 0.74rem; margin-top: 0.35rem; }
.mast-meta { text-align: right; }
.kicker { font-family: "Barlow Condensed", sans-serif; letter-spacing: 0.18em; text-transform: uppercase;
  color: #9a9488; font-size: 0.78rem; }
.led { font-family: "Share Tech Mono", ui-monospace, monospace; letter-spacing: 0.03em; line-height: 1; }
.led.bad { color: #ff4d6d; text-shadow: 0 0 16px rgba(255,77,109,0.45); }
.led.good { color: #3ee0ff; text-shadow: 0 0 16px rgba(62,224,255,0.35); }
.led.gold { color: #f6e3a4; text-shadow: 0 0 16px rgba(224,178,58,0.4); }
.kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 0.4rem 0 1rem; }
.kpi { background: linear-gradient(180deg, rgba(20,22,28,0.96), rgba(10,11,14,0.96));
  border: 1px solid rgba(224,178,58,0.24); border-radius: 14px; padding: 0.9rem 1rem 0.85rem;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.04); }
.kpi .led { font-size: 2.05rem; margin: 0.35rem 0 0.4rem; }
.kpi .sub { color: #b7b1a6; font-size: 0.84rem; }
.callout, .panel { background: linear-gradient(180deg, rgba(18,20,26,0.96), rgba(10,11,14,0.94));
  border: 1px solid rgba(224,178,58,0.22); border-radius: 14px; padding: 1rem 1.1rem; margin: 0.35rem 0 0.9rem; }
.callout p { margin: 0.35rem 0 0; color: #f3efe4; font-size: 1.02rem; line-height: 1.5; }
.stack { display: flex; flex-direction: column; gap: 12px; }
.ticket { position: relative; overflow: hidden; border-radius: 16px;
  background: linear-gradient(180deg, #14161c, #0c0d11);
  border: 1px solid rgba(224,178,58,0.26);
  box-shadow: 0 12px 28px rgba(0,0,0,0.28); padding: 0.85rem 1rem 0.75rem; }
.ticket-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.match { display: grid; grid-template-columns: 1fr auto 1fr; gap: 8px; align-items: center; margin-top: 0.35rem; }
.club { position: relative; display: flex; flex-direction: column; align-items: center; text-align: center; min-width: 0; }
.club.away { align-items: flex-start; text-align: left; }
.club.home { align-items: flex-end; text-align: right; }
.halo { position: absolute; width: 120px; height: 90px; filter: blur(8px); opacity: 0.55; z-index: 0; }
.team-link { display: inline-flex; position: relative; z-index: 2; cursor: pointer; border-radius: 8px; text-decoration: none; }
.team-link:hover img, .team-link:focus-visible img { filter: drop-shadow(0 0 8px #e0b23a); transform: scale(1.08); }
.team-link:focus-visible { outline: 2px solid #e0b23a; }
.team-link img { transition: transform .15s ease, filter .15s ease; }
.logo { height: 74px; width: 74px; object-fit: contain; position: relative; z-index: 1; }
.word { height: 28px; max-width: 156px; object-fit: contain; margin-top: 0.2rem; position: relative; z-index: 1;
  background: rgba(243,239,228,0.94); border-radius: 4px; padding: 2px 6px; }
.nick { font-family: "Barlow Condensed", sans-serif; letter-spacing: 0.14em; font-size: 1.15rem; color: #f3efe4; position: relative; z-index: 1; }
.rec { color: #b7b1a6; font-size: 0.82rem; position: relative; z-index: 1; }
.at { font-family: "Barlow Condensed", sans-serif; letter-spacing: 0.22em; color: #e0b23a;
  font-size: 1.35rem; font-weight: 600; padding: 0 0.2rem; }
.prices { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 0.75rem; }
.price { background: rgba(255,255,255,0.02); border-top: 1px solid rgba(224,178,58,0.18); padding-top: 0.4rem; }
.price span { display: block; color: #9a9488; letter-spacing: 0.14em; font-size: 0.68rem; font-family: "Barlow Condensed", sans-serif; }
.price strong { display: block; color: #f6e3a4; font-family: "Share Tech Mono", monospace; font-size: 1.02rem; margin-top: 0.15rem; }
.price em { display: block; color: #b7b1a6; font-style: normal; font-size: 0.78rem; }
.why { margin-top: 0.55rem; color: #b7b1a6; font-size: 0.8rem; }
.why b { color: #f3efe4; font-weight: 500; }
.badge { font-family: "Barlow Condensed", sans-serif; letter-spacing: 0.16em; font-size: 0.82rem;
  padding: 0.2rem 0.65rem; border-radius: 999px; }
.badge.strong { background: #e0b23a; color: #1a1404; }
.badge.play { color: #3ee0ff; border: 1px solid rgba(62,224,255,0.55); }
.badge.lean { color: #f3efe4; border: 1px solid rgba(243,239,228,0.4); }
.badge.pass, .badge.noline { color: #9a9488; border: 1px solid rgba(154,148,136,0.4); }
.div-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.division { border: 1px solid rgba(224,178,58,0.2); border-radius: 14px; padding: 0.7rem 0.75rem 0.4rem; background: #0e1014; }
.division h3 { margin: 0 0 0.45rem; font-size: 0.95rem; color: #f6e3a4; }
.srow { display: grid; grid-template-columns: 42px 1fr 1.3fr auto; gap: 8px; align-items: center;
  padding: 0.38rem 0; border-top: 1px solid rgba(255,255,255,0.04); }
.srow img.logo-sm { height: 36px; width: 36px; object-fit: contain; }
.sname { font-family: "Barlow Condensed", sans-serif; letter-spacing: 0.08em; font-size: 1rem; }
.smeta { color: #9a9488; font-size: 0.75rem; }
.track { height: 7px; background: #1c1e26; border-radius: 99px; overflow: hidden; }
.fill { height: 100%; border-radius: 99px; }
.desk { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
.desk th { text-align: left; color: #9a9488; font-weight: 500; letter-spacing: 0.12em; font-size: 0.72rem;
  font-family: "Barlow Condensed", sans-serif; padding: 0.4rem 0.35rem; border-bottom: 1px solid rgba(224,178,58,0.3); }
.desk td { padding: 0.45rem 0.35rem; border-bottom: 1px solid rgba(255,255,255,0.04); }
.desk td.num, .desk th.num { text-align: right; font-family: "Share Tech Mono", monospace; }
.bad { color: #ff4d6d; } .good { color: #3ee0ff; } .gold { color: #f6e3a4; }
.futures { display: flex; flex-direction: column; gap: 4px; }
.sb-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.sb-card { display: flex; align-items: center; justify-content: space-between; gap: 8px;
  border: 1px solid rgba(224,178,58,0.2); border-radius: 12px; padding: 0.55rem 0.7rem; background: #101218; }
.pair { display: flex; align-items: center; gap: 6px; }
.seed-col h3 { color: #f6e3a4; letter-spacing: 0.14em; }
@media (max-width: 860px) {
  .kpi-grid, .prices, .div-grid, .sb-grid { grid-template-columns: 1fr 1fr; }
  .match { grid-template-columns: 1fr auto 1fr; }
  .logo { height: 58px; width: 58px; }
  .club.away, .club.home { align-items: center; text-align: center; }
  .mast { flex-direction: column; align-items: flex-start; }
  .mast-meta { text-align: left; }
  .srow { grid-template-columns: 36px 1fr auto; }
  .srow .track { display: none; }
}
@media (max-width: 560px) {
  .kpi-grid, .prices, .sb-grid { grid-template-columns: 1fr; }
  .brand { font-size: 1.45rem; letter-spacing: 0.22em; }
}
</style>
        """
    )


@st.cache_data(show_spinner=False)
def load_bundle() -> dict:
    metrics = json.loads((OUT / "metrics.json").read_text())

    def csv(name: str) -> pd.DataFrame:
        frame = pd.read_csv(OUT / name)
        # Older model exports omitted the UI-only confidence tier.
        if {"bet_prob", "has_spread"}.issubset(frame.columns):
            prob = pd.to_numeric(frame["bet_prob"], errors="coerce")
            posted = frame["has_spread"].astype(str).str.lower().isin(["true", "1", "1.0"])
            frame["tier"] = np.select(
                [posted & (prob >= 0.62), posted & (prob >= 0.58),
                 posted & (prob >= 0.55), posted & prob.notna()],
                ["strong", "play", "lean", "pass"], default=""
            )
        return frame

    return {
        "metrics": metrics,
        "backtest_2026": csv("backtest_2026.csv"),
        "backtest_2025_frozen": csv("backtest_2025_frozen.csv"),
        "backtest_2025_walkforward": csv("backtest_2025_walkforward.csv"),
        "this_week": csv("this_week.csv"),
        "remaining": csv("remaining_games.csv"),
        "standings": csv("standings.csv"),
        "sb_matchups": csv("sb_matchups.csv"),
        "modal_bracket": csv("modal_bracket.csv"),
        "shap": csv("shap_importance.csv"),
        "teams": csv("teams.csv"),
        "cal_cover": csv("calibration_2026_cover.csv"),
        "cal_win": csv("calibration_2026_win.csv"),
    }


@st.cache_resource(show_spinner=False)
def mark_uris() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for kind, folder in (("logo", "logos"), ("word", "wordmarks")):
        bucket = {}
        for path in (ROOT / "assets" / folder).glob("*.png"):
            raw = base64.b64encode(path.read_bytes()).decode("ascii")
            bucket[path.stem] = f"data:image/png;base64,{raw}"
        out[kind] = bucket
    return out


def data() -> dict:
    bundle = load_bundle()
    if "metrics" not in bundle:
        st.error("Precomputed outputs are missing. Run python run_backtest.py.")
        st.stop()
    return bundle


def sidebar(bundle: dict) -> None:
    metrics = bundle["metrics"]
    block = metrics["seasons"]["2026_walkforward"]
    unit_tone = tone_signed(block["model"]["all"]["units"])
    with st.sidebar:
        show('<div class="brand" style="font-size:1.15rem">LINE DESK</div>')
        st.caption("Fundamental NFL margin model. Graded against the closing number.")
        show(
            f"""
<div class="panel">
  <div class="kicker">2026 walk-forward</div>
  <div class="led {unit_tone}" style="font-size:1.6rem;margin:0.4rem 0">{block['model']['all']['units']:+.1f}</div>
  <div class="sub">units at the close · hit {block['model']['all']['hit_rate']:.1%}</div>
  <div class="kicker" style="margin-top:0.7rem">Margin RMSE</div>
  <div style="margin-top:0.25rem">Model <b class="bad">{block['margin']['rmse_model']:.2f}</b></div>
  <div>Close <b class="good">{block['margin']['rmse_market']:.2f}</b></div>
</div>
            """
        )
        st.caption(f"Through {metrics['data_through']} · {metrics['generated_at']}")
        st.caption("Research desk. Not a wagering recommendation.")
        st.caption("Giulio Piccinonna")


def masthead(bundle: dict) -> None:
    metrics = bundle["metrics"]
    through = pd.to_datetime(metrics["data_through"]).strftime("%b %-d, %Y").replace(" 0", " ")
    # %-d is not portable on every libc; fall back below if needed.
    try:
        through = pd.to_datetime(metrics["data_through"]).strftime("%b %-d, %Y")
    except ValueError:
        through = pd.to_datetime(metrics["data_through"]).strftime("%b %d, %Y").replace(" 0", " ")
    show(
        f"""
<header class="mast">
  <div>
    <div class="brand">LINE DESK</div>
    <div class="tag">NFL margin model · against the closing number</div>
  </div>
  <div class="mast-meta">
    <div class="led gold" style="font-size:1.35rem">WK {int(metrics['current_week'])}</div>
    <div class="tag">Through {through}</div>
  </div>
</header>
        """
    )


def _finite(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def pct(value, digits=1) -> str:
    if not _finite(value):
        return "—"
    return f"{float(value):.{digits}%}"


def signed_units(value) -> str:
    if not _finite(value):
        return "—"
    return f"{float(value):+.1f}"


def tone_hit(summary: dict, breakeven: float) -> str:
    hit = summary.get("hit_rate")
    hi = (summary.get("hit_ci") or [None, None])[1]
    lo = (summary.get("hit_ci") or [None, None])[0]
    if not _finite(hit):
        return "gold"
    if _finite(hi) and hi < breakeven:
        return "bad"
    if _finite(lo) and lo > breakeven:
        return "good"
    if hit >= breakeven:
        return "gold"
    return "bad"


def tone_signed(value) -> str:
    if not _finite(value):
        return "gold"
    return "good" if value > 0 else "bad" if value < 0 else "gold"


def section(kicker: str, title: str) -> None:
    show(f'<div class="kicker">{kicker}</div><h2 style="margin:0.15rem 0 0.6rem">{title}</h2>')


def callout(kicker: str, text: str) -> None:
    show(f'<div class="callout"><div class="kicker">{kicker}</div><p>{text}</p></div>')


def kpi_grid(cards: list[dict]) -> None:
    bits = []
    for card in cards:
        bits.append(
            f"""
<article class="kpi">
  <div class="kicker">{card['label']}</div>
  <div class="led {card.get('tone','gold')}">{card['value']}</div>
  <div class="sub">{card['sub']}</div>
</article>
            """
        )
    show(f'<div class="kpi-grid">{"".join(bits)}</div>')


def apply_layout(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PANEL,
        font=dict(family="Barlow, Segoe UI, sans-serif", color=CREAM, size=13),
        margin=dict(l=48, r=18, t=36, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
        hoverlabel=dict(bgcolor="#14161c", bordercolor=GOLD, font=dict(color=CREAM)),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def _record(row: pd.Series) -> str:
    text = f"{int(row.wins)}–{int(row.losses)}"
    if int(row.ties):
        text += f"–{int(row.ties)}"
    diff = float(row.point_diff)
    text += f"  {diff:+.0f}"
    return text


def _line_text(home: str, away: str, number) -> str:
    if not _finite(number):
        return "NOT POSTED"
    number = float(number)
    if abs(number) < 0.05:
        return "PK"
    if number > 0:
        return f"{home} −{abs(number):.1f}"
    return f"{away} −{abs(number):.1f}"


def _american(odds) -> str:
    if not _finite(odds):
        return "−110"
    odds = int(round(float(odds)))
    if odds < 0:
        return f"−{abs(odds)}"
    return f"+{odds}"


def _when(row: pd.Series) -> str:
    day = pd.to_datetime(row.gameday)
    try:
        date = day.strftime("%a · %b %-d").upper()
    except ValueError:
        date = day.strftime("%a · %b %d").upper()
    clock = row.gametime if isinstance(row.gametime, str) else ""
    if isinstance(clock, str) and ":" in clock:
        hour, minute = clock.split(":")[:2]
        hour_i = int(hour)
        suffix = "AM" if hour_i < 12 else "PM"
        hour_12 = hour_i % 12 or 12
        return f"{date} · {hour_12}:{minute} ET"
    return date


def team_logo_link(abbr: str, logo: str, css: str = "logo") -> str:
    """Keep the existing logo, with an accessible same-app team link."""
    club = escape(str(abbr), quote=True)
    url = "/team?club=" + quote(str(abbr), safe="")
    return (f'<a class="team-link" href="{url}" target="_self" '
            f'aria-label="Explore {club}" title="Explore {club}">'
            f'<img class="{css}" src="{escape(logo, quote=True)}" alt="{club}"></a>')


def _club(abbr: str, side: str, info: dict, record: str, uris: dict) -> str:
    color = info.get("team_color") or GOLD
    logo = uris["logo"].get(abbr, "")
    word = uris["word"].get(abbr, "")
    word_html = f'<img class="word" src="{word}" alt="">' if word else f'<div class="nick">{info.get("team_nick", abbr)}</div>'
    return f"""
<div class="club {side}">
  <div class="halo" style="background: radial-gradient(circle, {color} 0%, transparent 70%)"></div>
  {team_logo_link(abbr, logo)}
  {word_html}
  <div class="rec">{record}</div>
</div>
"""


def _drivers(row: pd.Series) -> str:
    bits = []
    for rank in (1, 2, 3):
        name = row.get(f"driver_{rank}") if hasattr(row, "get") else None
        pts = row.get(f"driver_{rank}_pts") if hasattr(row, "get") else None
        if not isinstance(name, str) or not _finite(pts):
            continue
        way = "toward home" if float(pts) >= 0 else "toward away"
        bits.append(f"<b>{name}</b> {float(pts):+.1f} {way}")
    if not bits:
        return ""
    return f'<div class="why">{" · ".join(bits)}</div>'


def tickets_html(
    frame: pd.DataFrame,
    standings: pd.DataFrame,
    teams: pd.DataFrame,
    limit: int | None = None,
    sort: bool = True,
) -> str:
    uris = mark_uris()
    info = teams.set_index("team_abbr").to_dict(orient="index")
    records = standings.set_index("team").to_dict(orient="index")
    rows = frame.sort_values(["gameday", "gametime", "game_id"], na_position="last") if sort else frame
    if limit:
        rows = rows.head(limit)
    cards = []
    for row in rows.itertuples(index=False):
        series = pd.Series(row._asdict())
        home, away = series.home_team, series.away_team
        has_line = bool(series.has_spread) if "has_spread" in series and _finite(series.has_spread) else _finite(series.spread_line)
        raw_tier = series.get("tier", "")
        tier = raw_tier if isinstance(raw_tier, str) else ""
        if not has_line:
            tier_class, tier_name = "noline", "NO LINE"
        else:
            tier_class, tier_name = (tier or "pass"), TIER_LABEL.get(tier or "pass", "PASS")
        home_rec = _record(pd.Series(records[home])) if home in records else ""
        away_rec = _record(pd.Series(records[away])) if away in records else ""
        if has_line and _finite(series.bet_prob):
            cover_team = series.bet_team
            cover_value = f"{float(series.bet_prob):.0%}"
            edge = f"edge {float(series.edge):+.1f}"
        else:
            cover_team, cover_value, edge = "—", "—", "no number"
        su_team = home if float(series.p_home_win) >= 0.5 else away
        su_p = float(series.p_home_win) if su_team == home else 1 - float(series.p_home_win)
        home_price = series.home_spread_odds if has_line and series.spread_line > 0 else series.away_spread_odds if has_line else np.nan
        cards.append(
            f"""
<article class="ticket">
  <div class="ticket-top">
    <div class="kicker">{_when(series)}</div>
    <div class="badge {tier_class}">{tier_name}</div>
  </div>
  <div class="match">
    {_club(away, "away", info.get(away, {}), away_rec, uris)}
    <div class="at">AT</div>
    {_club(home, "home", info.get(home, {}), home_rec, uris)}
  </div>
  <div class="prices">
    <div class="price"><span>VEGAS LINE</span><strong>{_line_text(home, away, series.spread_line if has_line else np.nan)}</strong><em>{_american(home_price) if has_line else "not posted"}</em></div>
    <div class="price"><span>MODEL LINE</span><strong>{_line_text(home, away, series.mu_xgb)}</strong><em>no market spread in the fit</em></div>
    <div class="price"><span>COVER</span><strong>{cover_value} {cover_team}</strong><em>{edge}</em></div>
    <div class="price"><span>STRAIGHT UP</span><strong>{su_p:.0%} {su_team}</strong><em>P(win) from the margin</em></div>
  </div>
  {_drivers(series)}
</article>
            """
        )
    return f'<div class="stack">{"".join(cards)}</div>'


def render_spotlight() -> None:
    """Largest 2026 disagreements the model line won, next to the largest it lost."""
    path = OUT / "edge_spotlight.json"
    if not path.exists():
        return
    payload = json.loads(path.read_text())
    overall = payload["overall"]
    edge3 = payload["edge_3"]
    edge15 = payload["edge_1_5"]
    callout(
        "EDGE SPOTLIGHT",
        (
            f"The model line was closer to the final margin than the close in {overall['closer_rate']:.1%} of {overall['n']} "
            f"2026 games (MAE {overall['mae_model']:.2f} vs the close {overall['mae_vegas']:.2f}). "
            f"On gaps of at least 3 points it was closer {edge3['closer_rate']:.1%} of the time and those sides covered "
            f"{edge3['hit_rate']:.1%} ({edge3['units']:+.1f} units, n={edge3['decided']}). "
            f"Gaps of at least 1.5 points covered {edge15['hit_rate']:.1%} ({edge15['units']:+.1f} units). "
            f"{payload['clv']['reason']} "
            "The cards are the three largest material disagreements the model won on absolute error, and the three largest it lost."
        ),
    )
    uris = mark_uris()
    left, right = st.columns(2)
    for column, title, rows in (
        (left, "Closer than the close", payload["wins"]),
        (right, "Misses on the biggest gaps", payload["misses"]),
    ):
        with column:
            show(f'<div class="kicker">{title}</div>')
            show(_spotlight_cards(rows, uris))


def _spotlight_cards(rows: list[dict], uris: dict) -> str:
    cards = []
    for row in rows:
        won = row["kind"] == "closer"
        badge = "CLOSER" if won else "MISS"
        badge_class = "play" if won else "strong"
        if row["outcome"] == 1:
            side = f"{row['bet_team']} covered"
        elif row["outcome"] == -1:
            side = f"{row['bet_team']} did not cover"
        else:
            side = "push"
        drivers = " · ".join(
            f"<b>{d['label']}</b> {d['points']:+.1f} toward {d['toward']}" for d in row["drivers"]
        )
        away_logo = uris["logo"].get(row["away_team"], "")
        home_logo = uris["logo"].get(row["home_team"], "")
        cards.append(
            f"""
<article class="ticket">
  <div class="ticket-top">
    <div class="kicker">WK {row['week']} · {row['gameday']}</div>
    <div class="badge {badge_class}">{badge}</div>
  </div>
  <div class="match">
    <div class="club away">{team_logo_link(row["away_team"], away_logo)}<div class="nick">{row['away_team']}</div><div class="rec">{row['away_score']}</div></div>
    <div class="at">AT</div>
    <div class="club home">{team_logo_link(row["home_team"], home_logo)}<div class="nick">{row['home_team']}</div><div class="rec">{row['home_score']}</div></div>
  </div>
  <div class="prices">
    <div class="price"><span>MODEL LINE</span><strong>{row['model_line_text']}</strong><em>error {row['model_ae']:.1f}</em></div>
    <div class="price"><span>VEGAS LINE</span><strong>{row['vegas_line_text']}</strong><em>error {row['vegas_ae']:.1f}</em></div>
    <div class="price"><span>GAP</span><strong>{row['edge']:+.1f}</strong><em>{side}</em></div>
    <div class="price"><span>MARGIN</span><strong>{row['margin']:+.0f}</strong><em>home minus away</em></div>
  </div>
  <div class="why">{drivers}</div>
</article>
            """
        )
    return f'<div class="stack">{"".join(cards)}</div>'


def render_tickets(
    frame: pd.DataFrame,
    standings: pd.DataFrame,
    teams: pd.DataFrame,
    limit: int | None = None,
    sort: bool = True,
) -> None:
    if frame.empty:
        st.info("No games match these filters.")
        return
    show(tickets_html(frame, standings, teams, limit=limit, sort=sort))


def desk_table(headers: list[str], rows: list[list[str]], numeric_from: int = 1) -> str:
    ths = []
    for i, header in enumerate(headers):
        cls = "num" if i >= numeric_from else ""
        ths.append(f'<th class="{cls}">{header}</th>')
    body = []
    for row in rows:
        tds = []
        for i, cell in enumerate(row):
            cls = "num" if i >= numeric_from else ""
            tds.append(f'<td class="{cls}">{cell}</td>')
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f'<table class="desk"><thead><tr>{"".join(ths)}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def standings_board(standings: pd.DataFrame, teams: pd.DataFrame, conference: str | None = None) -> None:
    uris = mark_uris()
    frame = standings.copy()
    if conference:
        frame = frame[frame["team_conf"] == conference]
    divisions = list(dict.fromkeys(frame.sort_values("team_division")["team_division"]))
    blocks = []
    for division in divisions:
        part = frame[frame["team_division"] == division].sort_values("proj_wins", ascending=False)
        rows = []
        for rec in part.itertuples(index=False):
            color = rec.team_color or GOLD
            logo = uris["logo"].get(rec.team, "")
            width = max(4, min(100, 100 * float(rec.proj_wins) / 17))
            rows.append(
                f"""
<div class="srow">
  {team_logo_link(rec.team, logo, "logo-sm")}
  <div>
    <div class="sname">{rec.team_nick.upper()}</div>
    <div class="smeta">{_record(pd.Series(rec._asdict()))} · proj {rec.proj_wins:.1f}</div>
  </div>
  <div class="track" title="Projected wins"><div class="fill" style="width:{width:.0f}%;background:{color}"></div></div>
  <div style="text-align:right">
    <div class="led gold" style="font-size:1rem">{rec.p_playoffs:.0%}</div>
    <div class="smeta">playoff</div>
  </div>
</div>
                """
            )
        blocks.append(f'<section class="division"><h3>{division.upper()}</h3>{"".join(rows)}</section>')
    show(f'<div class="div-grid">{"".join(blocks)}</div>')


def futures_board(standings: pd.DataFrame, conference: str) -> None:
    uris = mark_uris()
    part = standings[standings["team_conf"] == conference].sort_values("p_champion", ascending=False)
    rows = []
    for rec in part.itertuples(index=False):
        logo = uris["logo"].get(rec.team, "")
        width = max(2, 100 * float(rec.p_champion) / 0.30)
        width = min(100, width)
        rows.append(
            f"""
<div class="srow">
  {team_logo_link(rec.team, logo, "logo-sm")}
  <div>
    <div class="sname">{rec.team_nick.upper()}</div>
    <div class="smeta">{_record(pd.Series(rec._asdict()))} · bye {rec.p_bye:.0%} · SB {rec.p_superbowl:.0%}</div>
  </div>
  <div class="track"><div class="fill" style="width:{width:.0f}%;background:{rec.team_color}"></div></div>
  <div style="text-align:right">
    <div class="led gold" style="font-size:1.05rem">{fair_american(rec.p_champion)}</div>
    <div class="smeta">{rec.p_champion:.1%}</div>
  </div>
</div>
            """
        )
    show(f'<section class="division"><h3>{conference} · WIN SUPER BOWL</h3>{"".join(rows)}</section>')


def fair_american(prob: float) -> str:
    if not _finite(prob) or prob <= 0 or prob >= 1:
        return "—"
    prob = float(prob)
    if prob >= 0.5:
        return f"−{int(round(100 * prob / (1 - prob)))}"
    return f"+{int(round(100 * (1 - prob) / prob))}"


def team_color_bar(labels: list[str], values: list[float], colors: list[str], title: str, x_title: str) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            y=labels[::-1],
            x=values[::-1],
            orientation="h",
            marker=dict(color=colors[::-1], line=dict(color="rgba(224,178,58,0.35)", width=0.6)),
            hovertemplate="%{y}: %{x:.1%}<extra></extra>" if max(values or [0]) <= 1 else "%{y}: %{x:.2f}<extra></extra>",
        )
    )
    apply_layout(fig, height=max(320, 28 * len(labels) + 80))
    fig.update_layout(title=dict(text=title, font=dict(size=16, color=GOLD_BRIGHT), x=0), xaxis_title=x_title, yaxis_title="")
    fig.update_layout(margin=dict(l=110, r=20, t=48, b=40))
    uris = mark_uris()["logo"]
    for label in labels:
        if label not in uris:
            continue
        fig.add_layout_image(
            source=uris[label],
            xref="paper",
            yref="y",
            x=-0.02,
            y=label,
            sizex=0.08,
            sizey=0.85,
            xanchor="right",
            yanchor="middle",
            sizing="contain",
            layer="above",
        )
    return fig


def chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})
