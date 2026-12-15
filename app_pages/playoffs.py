import streamlit as st

from app_pages.ui import (
    callout,
    chart,
    data,
    fair_american,
    futures_board,
    mark_uris,
    section,
    team_color_bar,
)

bundle = data()
standings = bundle["standings"]
modal = bundle["modal_bracket"]
pairs = bundle["sb_matchups"].head(6)
uris = mark_uris()

section("FUTURES", "Playoff and Super Bowl odds")
callout(
    "MODEL SCENARIOS, NOT A PRICE",
    "Eight thousand seasons from the current ratings. The higher seed hosts until the Super Bowl, which is neutral. "
    "Tie-breaks are win percentage, head-to-head, division record for clubs in the same division, conference record, point differential, then a coin flip. "
    "Strength does not update as the simulation plays the rest of the year, and a first-round bye is not given extra rest. "
    "Championship odds follow the margin model, not the current seed, so a club can be a longer shot to win its division than to win in January if the model rates it higher than the teams ahead of it. "
    "The 2026 backtest says this model is wider and less accurate than the close, so these futures are too sharp. Read them as a fundamental scenario.",
)

left, right = st.columns(2)
with left:
    futures_board(standings, "AFC")
with right:
    futures_board(standings, "NFC")

section("BRACKET", "Most likely seed, marginally")
st.caption("Each seed is the club with the highest probability of landing there, assigned without replacement. It is not one simulated bracket.")
cols = st.columns(2)
for column, conference in zip(cols, ("AFC", "NFC")):
    with column:
        part = modal[modal["conference"] == conference].sort_values("seed")
        bits = [f'<section class="division seed-col"><h3>{conference}</h3>']
        info = standings.set_index("team")
        for rec in part.itertuples(index=False):
            logo = uris["logo"].get(rec.team, "")
            nick = info.loc[rec.team, "team_nick"] if rec.team in info.index else rec.team
            bits.append(
                f"""
<div class="srow">
  <div class="led gold" style="font-size:1rem">{int(rec.seed)}</div>
  <div style="display:flex;align-items:center;gap:8px">
    <img class="logo-sm" src="{logo}" alt="">
    <div>
      <div class="sname">{str(nick).upper()}</div>
      <div class="smeta">P(this seed) {rec.p_seed:.0%}</div>
    </div>
  </div>
  <div></div>
  <div class="smeta" style="text-align:right">{fair_american(float(info.loc[rec.team, 'p_champion']))}</div>
</div>
                """
            )
        bits.append("</section>")
        st.html("".join(bits))

section("MATCHUPS", "Most likely Super Bowls")
cards = []
for rec in pairs.itertuples(index=False):
    a_logo = uris["logo"].get(rec.afc, "")
    n_logo = uris["logo"].get(rec.nfc, "")
    cards.append(
        f"""
<div class="sb-card">
  <div class="pair"><img class="logo-sm" src="{a_logo}" alt=""><span class="sname">{rec.afc}</span></div>
  <div class="kicker">vs</div>
  <div class="pair"><img class="logo-sm" src="{n_logo}" alt=""><span class="sname">{rec.nfc}</span></div>
  <div class="led gold">{rec.probability:.1%}</div>
</div>
        """
    )
st.html(f'<div class="sb-grid">{"".join(cards)}</div>')

top = standings.sort_values("p_champion", ascending=False).head(12)
chart(
    team_color_bar(
        top["team"].tolist(),
        top["p_champion"].tolist(),
        top["team_color"].tolist(),
        "Super Bowl win probability",
        "Model probability",
    )
)
