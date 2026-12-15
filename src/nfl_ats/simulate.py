"""Rest-of-season win totals and a simplified NFL playoff bracket.

Team strength is frozen at the last completed week. Only the remaining
results are random. Tie-breaks are a documented subset of the NFL procedure:
win percentage, head-to-head point differential, division win percentage
(when the two teams share a division), conference win percentage, point
differential, then a sim-specific coin flip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nfl_ats.config import N_SIMS, SEED


@dataclass
class Table:
    wins: np.ndarray
    losses: np.ndarray
    ties: np.ndarray
    div_w: np.ndarray
    div_l: np.ndarray
    div_t: np.ndarray
    conf_w: np.ndarray
    conf_l: np.ndarray
    conf_t: np.ndarray
    pdiff: np.ndarray
    h2h: np.ndarray


def is_better(
    i: int,
    j: int,
    table: Table,
    same_division: bool,
    rand_key: np.ndarray,
) -> bool:
    """True when team i should be ranked ahead of team j."""

    def pct(w, l, t, a, b):
        games = w[a] + l[a] + t[a]
        if games <= 0:
            return -1.0
        return (w[a] + 0.5 * t[a]) / games

    wi = pct(table.wins, table.losses, table.ties, i, i)
    wj = pct(table.wins, table.losses, table.ties, j, j)
    if abs(wi - wj) > 1e-12:
        return wi > wj
    if abs(table.h2h[i, j]) > 1e-6:
        return table.h2h[i, j] > 0
    if same_division:
        def d_pct(k):
            games = table.div_w[k] + table.div_l[k] + table.div_t[k]
            if games <= 0:
                return 0.0
            return (table.div_w[k] + 0.5 * table.div_t[k]) / games

        di, dj = d_pct(i), d_pct(j)
        if abs(di - dj) > 1e-12:
            return di > dj

    def c_pct(k):
        games = table.conf_w[k] + table.conf_l[k] + table.conf_t[k]
        if games <= 0:
            return 0.0
        return (table.conf_w[k] + 0.5 * table.conf_t[k]) / games

    ci, cj = c_pct(i), c_pct(j)
    if abs(ci - cj) > 1e-12:
        return ci > cj
    if abs(table.pdiff[i] - table.pdiff[j]) > 1e-6:
        return table.pdiff[i] > table.pdiff[j]
    return bool(rand_key[i] > rand_key[j])


def _apply_result(table: Table, home: int, away: int, margin: float, is_div: bool, is_conf: bool) -> None:
    if margin > 0:
        table.wins[home] += 1
        table.losses[away] += 1
        if is_div:
            table.div_w[home] += 1
            table.div_l[away] += 1
        if is_conf:
            table.conf_w[home] += 1
            table.conf_l[away] += 1
    elif margin < 0:
        table.wins[away] += 1
        table.losses[home] += 1
        if is_div:
            table.div_w[away] += 1
            table.div_l[home] += 1
        if is_conf:
            table.conf_w[away] += 1
            table.conf_l[home] += 1
    else:
        table.ties[home] += 1
        table.ties[away] += 1
        if is_div:
            table.div_t[home] += 1
            table.div_t[away] += 1
        if is_conf:
            table.conf_t[home] += 1
            table.conf_t[away] += 1
    table.pdiff[home] += margin
    table.pdiff[away] -= margin
    table.h2h[home, away] += margin
    table.h2h[away, home] -= margin


def _copy_table(table: Table) -> Table:
    return Table(
        wins=table.wins.copy(),
        losses=table.losses.copy(),
        ties=table.ties.copy(),
        div_w=table.div_w.copy(),
        div_l=table.div_l.copy(),
        div_t=table.div_t.copy(),
        conf_w=table.conf_w.copy(),
        conf_l=table.conf_l.copy(),
        conf_t=table.conf_t.copy(),
        pdiff=table.pdiff.copy(),
        h2h=table.h2h.copy(),
    )


def _rank(indices: list[int], table: Table, divisions: np.ndarray, rand_key: np.ndarray) -> list[int]:
    def cmp_key(i: int):
        # Sort by repeated pairwise comparisons via a key is unsafe.
        # Use a simple insertion that calls is_better.
        return i

    ordered = list(indices)

    def better(a, b):
        return is_better(a, b, table, bool(divisions[a] == divisions[b]), rand_key)

    # Insertion sort. Four to sixteen teams.
    for i in range(1, len(ordered)):
        current = ordered[i]
        j = i - 1
        while j >= 0 and better(current, ordered[j]):
            ordered[j + 1] = ordered[j]
            j -= 1
        ordered[j + 1] = current
    del cmp_key
    return ordered


def seed_conference(
    members: list[int],
    division_groups: list[list[int]],
    table: Table,
    divisions: np.ndarray,
    rand_key: np.ndarray,
) -> list[int]:
    champs = []
    for group in division_groups:
        champs.append(_rank(group, table, divisions, rand_key)[0])
    champs = _rank(champs, table, divisions, rand_key)
    wild_pool = [team for team in members if team not in champs]
    wild = _rank(wild_pool, table, divisions, rand_key)[:3]
    return champs + wild


def _play(home: int, away: int, lookup: dict[tuple[str, str], float], names: list[str], sigma: float, rng: np.random.Generator, neutral: bool) -> int:
    if neutral:
        mu = 0.5 * (lookup[(names[home], names[away])] - lookup[(names[away], names[home])])
    else:
        mu = lookup[(names[home], names[away])]
    margin = float(rng.normal(mu, sigma))
    return home if margin > 0 else away


def _play_conference(
    seeds: list[int],
    lookup: dict[tuple[str, str], float],
    names: list[str],
    sigma: float,
    rng: np.random.Generator,
) -> tuple[int, int, int]:
    """Return (conference champion index, divisional qualifier count helper via side effects).

    Also returns the two conference-championship teams' indices packed as the champ
    and the runner-up so the caller can mark rounds. The third value is unused
    and kept for clarity in the caller, which tracks rounds itself.
    """
    # Wild card: 2 vs 7, 3 vs 6, 4 vs 5. Higher seed hosts.
    wc = [
        _play(seeds[1], seeds[6], lookup, names, sigma, rng, False),
        _play(seeds[2], seeds[5], lookup, names, sigma, rng, False),
        _play(seeds[3], seeds[4], lookup, names, sigma, rng, False),
    ]
    seed_no = {team: n + 1 for n, team in enumerate(seeds)}
    worst = max(wc, key=lambda team: seed_no[team])
    others = [team for team in wc if team != worst]
    others = sorted(others, key=lambda team: seed_no[team])
    div_winners = [
        _play(seeds[0], worst, lookup, names, sigma, rng, False),
        _play(others[0], others[1], lookup, names, sigma, rng, False),
    ]
    divisionalists = [seeds[0], *wc]
    finalists = div_winners
    host, visitor = sorted(finalists, key=lambda team: seed_no[team])
    champ = _play(host, visitor, lookup, names, sigma, rng, False)
    return champ, divisionalists, finalists


def simulate_season(
    teams: pd.DataFrame,
    played: pd.DataFrame,
    remaining: pd.DataFrame,
    lookup: dict[tuple[str, str], float],
    sigma: float,
    n_sims: int = N_SIMS,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    names = teams.sort_values("team_abbr")["team_abbr"].tolist()
    if len(names) != 32:
        raise RuntimeError(f"Expected 32 teams, found {len(names)}")
    index = {name: i for i, name in enumerate(names)}
    meta = teams.set_index("team_abbr").loc[names]
    conf = meta["team_conf"].to_numpy()
    division_name = meta["team_division"].to_numpy()
    div_codes, _ = pd.factorize(division_name)
    n = 32
    base = Table(
        wins=np.zeros(n),
        losses=np.zeros(n),
        ties=np.zeros(n),
        div_w=np.zeros(n),
        div_l=np.zeros(n),
        div_t=np.zeros(n),
        conf_w=np.zeros(n),
        conf_l=np.zeros(n),
        conf_t=np.zeros(n),
        pdiff=np.zeros(n),
        h2h=np.zeros((n, n)),
    )
    for row in played.itertuples(index=False):
        home = index[row.home_team]
        away = index[row.away_team]
        margin = float(row.home_score - row.away_score)
        is_div = bool(row.div_game)
        is_conf = bool(conf[home] == conf[away])
        _apply_result(base, home, away, margin, is_div, is_conf)

    rem_home = remaining["home_team"].map(index).to_numpy(dtype=int)
    rem_away = remaining["away_team"].map(index).to_numpy(dtype=int)
    rem_mu = remaining["mu_xgb"].to_numpy(dtype=float)
    rem_div = remaining["div_game"].to_numpy(dtype=float) > 0
    rem_conf = np.array([conf[h] == conf[a] for h, a in zip(rem_home, rem_away)])

    conf_members = {
        "AFC": [i for i in range(n) if conf[i] == "AFC"],
        "NFC": [i for i in range(n) if conf[i] == "NFC"],
    }
    div_groups = {}
    for side in ("AFC", "NFC"):
        groups = []
        for div in sorted({division_name[i] for i in conf_members[side]}):
            groups.append([i for i in conf_members[side] if division_name[i] == div])
        div_groups[side] = groups

    rng = np.random.default_rng(seed)
    margins = rng.normal(rem_mu, sigma, size=(n_sims, len(remaining)))
    make = np.zeros(n)
    bye = np.zeros(n)
    div_title = np.zeros(n)
    reach_conf = np.zeros(n)
    reach_sb = np.zeros(n)
    champ = np.zeros(n)
    sim_wins = np.zeros((n_sims, n))
    seed_counts = np.zeros((n, 8))
    pair_counts: dict[tuple[str, str], int] = {}

    for s in range(n_sims):
        table = _copy_table(base)
        for g in range(len(remaining)):
            _apply_result(table, int(rem_home[g]), int(rem_away[g]), float(margins[s, g]), bool(rem_div[g]), bool(rem_conf[g]))
        sim_wins[s] = table.wins
        rand_key = rng.random(n)
        seeds = {}
        champs = {}
        for side in ("AFC", "NFC"):
            seeded = seed_conference(conf_members[side], div_groups[side], table, div_codes, rand_key)
            seeds[side] = seeded
            for rank, team in enumerate(seeded, start=1):
                seed_counts[team, rank] += 1
                make[team] += 1
                if rank <= 4:
                    div_title[team] += 1
                if rank == 1:
                    bye[team] += 1
            conf_champ, divisionalists, finalists = _play_conference(seeded, lookup, names, sigma, rng)
            for team in divisionalists:
                pass
            for team in finalists:
                reach_conf[team] += 1
            champs[side] = conf_champ
            reach_sb[conf_champ] += 1
        afc = champs["AFC"]
        nfc = champs["NFC"]
        mu = 0.5 * (lookup[(names[afc], names[nfc])] - lookup[(names[nfc], names[afc])])
        sb_margin = float(rng.normal(mu, sigma))
        winner = afc if sb_margin > 0 else nfc
        champ[winner] += 1
        pair = (names[afc], names[nfc])
        pair_counts[pair] = pair_counts.get(pair, 0) + 1

    scale = float(n_sims)
    standings = pd.DataFrame(
        {
            "team": names,
            "wins": base.wins.astype(int),
            "losses": base.losses.astype(int),
            "ties": base.ties.astype(int),
            "div_wins": base.div_w.astype(int),
            "div_losses": base.div_l.astype(int),
            "conf_wins": base.conf_w.astype(int),
            "conf_losses": base.conf_l.astype(int),
            "point_diff": np.round(base.pdiff, 1),
            "sim_wins_mean": sim_wins.mean(axis=0),
            "wins_p10": np.quantile(sim_wins, 0.10, axis=0),
            "wins_p50": np.quantile(sim_wins, 0.50, axis=0),
            "wins_p90": np.quantile(sim_wins, 0.90, axis=0),
            "p_playoffs": make / scale,
            "p_division": div_title / scale,
            "p_bye": bye / scale,
            "p_conf": reach_conf / scale,
            "p_superbowl": reach_sb / scale,
            "p_champion": champ / scale,
        }
    )
    pairs = (
        pd.DataFrame([{"afc": a, "nfc": b, "n": c, "probability": c / scale} for (a, b), c in pair_counts.items()])
        .sort_values("probability", ascending=False)
        .reset_index(drop=True)
    )
    seed_rows = []
    for team_i, name in enumerate(names):
        for rank in range(1, 8):
            seed_rows.append({"team": name, "seed": rank, "probability": seed_counts[team_i, rank] / scale})
    seed_probs = pd.DataFrame(seed_rows)

    modal_rows = []
    for side in ("AFC", "NFC"):
        members = conf_members[side]
        taken = set()
        for rank in range(1, 8):
            best_team = None
            best_p = -1.0
            for team_i in members:
                if team_i in taken:
                    continue
                p = seed_counts[team_i, rank] / scale
                if p > best_p:
                    best_p = p
                    best_team = team_i
            taken.add(best_team)
            modal_rows.append(
                {
                    "conference": side,
                    "seed": rank,
                    "team": names[best_team],
                    "p_seed": best_p,
                }
            )
    modal = pd.DataFrame(modal_rows)
    return {"standings_sim": standings, "sb_matchups": pairs, "seed_probs": seed_probs, "modal_bracket": modal}
