#!/usr/bin/env python3
"""
Hot hand in professional tennis  --  Tennis Match Charting Project (Sackmann)

Pipeline
  1. parse TMCP point-by-point CSVs                      -> list[Match]
  2. null model by shuffling (3 variants) + verification
  3. permutation test (Monte Carlo p-value), 3 statistics
  4. simulation study: Miller-Sanjurjo bias, Type I error, power / Type II error, MDE
  5. bootstrap CIs (resampling whole matches): men vs women, surfaces

Usagehhyu
  python hot_hand_tennis.py --download --data-dir tmcp_data       # fetch data once
  python hot_hand_tennis.py --data-dir tmcp_data --out results    # full run
  python hot_hand_tennis.py --synthetic 400 --B 300 --quick        # self-test, no data needed

Statistic (per match, both players pooled; symmetric in the two players):
  D = P(A wins | A won previous point) + P(B wins | B won previous point) - 1
    = P(win | won previous) - P(win | lost previous)   (same number for A and B)
  Test statistic T = mean of D over matches.  Under independence E[D] is NOT 0 in a
  finite match (Miller & Sanjurjo bias), so the reference is always the shuffled /
  simulated null mean, never 0.
  Streak statistics: mean run length and longest run (consecutive points by one player).
"""
import argparse, glob, json, os, sys, time, urllib.request
from dataclasses import dataclass
import numpy as np
import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/"
FILES = ["charting-%s-matches.csv" % g for g in "mw"] + [
    "charting-%s-points-%s.csv" % (g, p) for g in "mw" for p in ("to-2009", "2010s", "2020s")]
KEYS = ("D", "mean_run", "longest")


# ----------------------------------------------------------------------------- 1. data
@dataclass
class Match:
    match_id: str
    gender: str          # "M" / "W"
    surface: str         # Hard / Clay / Grass / Carpet / Unknown
    svr: np.ndarray      # 0 = player 1 serves the point, 1 = player 2 serves
    p1win: np.ndarray    # bool, True = player 1 won the point

    @property
    def n(self):
        return len(self.svr)

    def server_won(self):
        return np.where(self.svr == 0, self.p1win, ~self.p1win)


def download(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    for f in FILES:
        dst = os.path.join(data_dir, f)
        if not os.path.exists(dst):
            print("downloading", f)
            urllib.request.urlretrieve(BASE_URL + f, dst)


def load_matches(data_dir, min_points=50):
    """Parse TMCP csvs. Uses columns match_id, Pt, Svr, PtWinner (points) and Surface (matches)."""
    out = []
    for g in "mw":
        meta = pd.read_csv(os.path.join(data_dir, "charting-%s-matches.csv" % g),
                           usecols=["match_id", "Surface"], encoding="latin-1", low_memory=False)
        surf = dict(zip(meta.match_id, meta.Surface.fillna("Unknown").astype(str).str.strip().str.title()))
        files = sorted(glob.glob(os.path.join(data_dir, "charting-%s-points-*.csv" % g)))
        pts = pd.concat([pd.read_csv(f, usecols=["match_id", "Pt", "Svr", "PtWinner"],
                                     encoding="latin-1", low_memory=False) for f in files])
        for c in ("Pt", "Svr", "PtWinner"):
            pts[c] = pd.to_numeric(pts[c], errors="coerce")
        pts = pts.dropna()
        pts = pts[pts.Svr.isin([1, 2]) & pts.PtWinner.isin([1, 2])]
        pts = pts.drop_duplicates(["match_id", "Pt"]).sort_values(["match_id", "Pt"])
        for mid, df in pts.groupby("match_id", sort=False):
            if len(df) < min_points:
                continue
            out.append(Match(mid, g.upper(), surf.get(mid, "Unknown"),
                             (df.Svr.values - 1).astype(np.int8), df.PtWinner.values == 1))
    return out


# ----------------------------------------------------------------------------- statistics
def hot_stats(w, streaks=True):
    """w: (B, n) bool, True = player 1 won the point. Returns dict of (B,) arrays."""
    prev, cur = w[:, :-1], w[:, 1:]
    nA = prev.sum(1)
    nB = prev.shape[1] - nA
    nAA = (prev & cur).sum(1)
    nBB = (~prev & ~cur).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        D = np.where((nA > 0) & (nB > 0), nAA / nA + nBB / nB - 1.0, 0.0)
    res = {"D": D}
    if streaks:
        change = w[:, 1:] != w[:, :-1]
        res["mean_run"] = w.shape[1] / (1.0 + change.sum(1))
        run = np.ones(w.shape[0], dtype=np.int32)
        best = run.copy()
        for t in range(change.shape[1]):
            run = np.where(change[:, t], 1, run + 1)
            best = np.maximum(best, run)
        res["longest"] = best.astype(float)
    return res


def pooled_conditional(matches):
    same = tot = 0
    for m in matches:
        same += int((m.p1win[1:] == m.p1win[:-1]).sum())
        tot += m.n - 1
    p = same / tot
    return {"P(win|won prev)": p, "P(win|lost prev)": 1 - p, "difference": 2 * p - 1}


# ----------------------------------------------------------------------------- 2. null models
def shuffle_rows(svr, W, B, rng, mode):
    """Make B shuffled copies of each row of W (R, n). Returns (W_shuf, SVR_shuf), both (R*B, n),
    replicate-major (reshape to (R, B) afterwards).

    mode "joint"      : permute whole points (server + winner travel together). Literal
                        'shuffle the order of points keeping who served'. Keeps every
                        player's serve-win rate, destroys the game-by-game serve sequence.
    mode "stratified" : keep the serve sequence fixed, permute 'server won?' outcomes among
                        the points served by the same player. Exact null for 'outcomes are
                        conditionally independent given the server' (our primary null).
    mode "naive"      : permute only the winner column (shown only to illustrate the
                        serve confound; not used for inference).
    """
    R, n = W.shape
    RB = R * B
    if mode == "joint":
        Wr = np.repeat(W, B, axis=0)
        idx = np.argsort(rng.random((RB, n)), axis=1)
        return (np.take_along_axis(Wr, idx, 1),
                np.take_along_axis(np.broadcast_to(svr, (RB, n)), idx, 1))
    if mode == "naive":
        return rng.permuted(np.repeat(W, B, axis=0), axis=1), np.broadcast_to(svr, (RB, n))
    if mode == "stratified":
        sw = np.where(svr == 0, W, ~W)
        S = np.empty((RB, n), dtype=bool)
        for k in (0, 1):
            idx = np.flatnonzero(svr == k)
            if len(idx):
                S[:, idx] = rng.permuted(np.repeat(sw[:, idx], B, axis=0), axis=1)
        return np.where(svr == 0, S, ~S), np.broadcast_to(svr, (RB, n))
    raise ValueError(mode)


def verify_shuffle(matches, rng, B=100):
    """Real vs shuffled: serve advantage, serve-sequence structure, streakiness."""
    rows = []
    sub = matches if len(matches) <= 1500 else [matches[i] for i in rng.choice(len(matches), 1500, replace=False)]
    for mode in ("real", "joint", "stratified", "naive"):
        sw, same_srv, D, longest = [], [], [], []
        for m in sub:
            if mode == "real":
                W, S = m.p1win[None], m.svr[None]
            else:
                W, S = shuffle_rows(m.svr, m.p1win[None], B, rng, mode)
            # NB: in "naive" the winner column is shuffled but the server column is the original
            sw.append(np.where(S == 0, W, ~W).mean())
            same_srv.append((S[:, 1:] == S[:, :-1]).mean())
            st = hot_stats(W)
            D.append(st["D"].mean())
            longest.append(st["longest"].mean())
        rows.append({"data": mode, "P(server wins point)": np.mean(sw),
                     "P(same server as prev point)": np.mean(same_srv),
                     "mean D": np.mean(D), "mean longest run": np.mean(longest)})
    return pd.DataFrame(rows).set_index("data")


# ----------------------------------------------------------------------------- 3. permutation test
def permutation_test(matches, B, rng, mode="stratified"):
    M = len(matches)
    obs = np.zeros((M, 3))
    null = np.zeros((B, 3))
    null_mean_D = np.zeros(M)
    for i, m in enumerate(matches):
        o = hot_stats(m.p1win[None])
        W, _ = shuffle_rows(m.svr, m.p1win[None], B, rng, mode)
        s = hot_stats(W)
        obs[i] = [o[k][0] for k in KEYS]
        null += np.column_stack([s[k] for k in KEYS])
        null_mean_D[i] = s["D"].mean()
    T_obs, T_null = obs.mean(0), null / M
    res = {"mode": mode, "n_matches": M, "B": B}
    for j, k in enumerate(KEYS):
        mu, sd = T_null[:, j].mean(), T_null[:, j].std(ddof=1)
        res[k] = {"observed": T_obs[j], "null_mean": mu, "null_sd": sd,
                  "bias_corrected": T_obs[j] - mu, "z": (T_obs[j] - mu) / sd,
                  "p_one_sided_pos": (1 + (T_null[:, j] >= T_obs[j]).sum()) / (B + 1),
                  "p_two_sided": (1 + (np.abs(T_null[:, j] - mu) >= abs(T_obs[j] - mu)).sum()) / (B + 1)}
    per_match_corrected = obs[:, 0] - null_mean_D        # used by the bootstrap
    return res, T_null, per_match_corrected


# ----------------------------------------------------------------------------- 4. simulation
def serve_probs(m):
    sw = m.server_won()
    q1 = sw[m.svr == 0].mean() if (m.svr == 0).any() else 0.62
    q2 = sw[m.svr == 1].mean() if (m.svr == 1).any() else 0.62
    return q1, q2


def simulate_points(svr, q1, q2, delta, R, rng):
    """R replicate point sequences with a known hot-hand effect.
    delta = P(win | won prev) - P(win | lost prev). Implemented symmetrically: +delta/2 for the
    winner of the previous point, -delta/2 for the loser (so a '2 pp boost' is delta = 0.04).
    delta = 0 gives truly independent points with the observed serve structure/skill."""
    n = len(svr)
    base = np.where(svr == 0, q1, 1 - q2)               # P(player 1 wins point t)
    if delta == 0:
        return rng.random((R, n)) < base
    w = np.empty((R, n), dtype=bool)
    w[:, 0] = rng.random(R) < base[0]
    for t in range(1, n):
        p = np.clip(base[t] + np.where(w[:, t - 1], delta / 2, -delta / 2), 0.005, 0.995)
        w[:, t] = rng.random(R) < p
    return w


def simulation_study(matches, deltas, R, B, rng, alpha=0.05, n_sub=200):
    """For each true effect delta: simulate R datasets (n_sub matches, real serve structure),
    run the stratified permutation test on each. Returns a table with
      raw_estimate        mean of T  (at delta=0 this is the Miller-Sanjurjo bias)
      corrected_estimate  T minus permutation-null mean (should recover delta)
      rejection_rate      = Type I error at delta=0, power at delta>0 ; Type II = 1 - power."""
    idx = rng.choice(len(matches), min(n_sub, len(matches)), replace=False)
    sub = [matches[i] for i in idx]
    probs = [serve_probs(m) for m in sub]
    rows = []
    for d in deltas:
        t0 = time.time()
        obsD = np.zeros(R)
        nullD = np.zeros((R, B))
        for m, (q1, q2) in zip(sub, probs):
            Wr = simulate_points(m.svr, q1, q2, d, R, rng)
            obsD += hot_stats(Wr, streaks=False)["D"]
            Ws, _ = shuffle_rows(m.svr, Wr, B, rng, "stratified")
            nullD += hot_stats(Ws, streaks=False)["D"].reshape(R, B)
        obsD /= len(sub)
        nullD /= len(sub)
        p = (1 + (nullD >= obsD[:, None]).sum(1)) / (B + 1)
        rej = (p <= alpha).mean()
        rows.append({"true_delta": d, "raw_estimate": obsD.mean(),
                     "ms_bias(null mean)": nullD.mean(),
                     "corrected_estimate": (obsD - nullD.mean(1)).mean(),
                     "rejection_rate": rej, "mc_se": np.sqrt(rej * (1 - rej) / R),
                     "type2_error": 1 - rej if d > 0 else np.nan})
        print("   delta=%.3f  reject=%.3f  (%.0fs)" % (d, rej, time.time() - t0))
    tab = pd.DataFrame(rows)
    pw = tab[tab.true_delta > 0]
    mde = np.nan
    if (pw.rejection_rate >= 0.8).any():
        j = np.argmax(pw.rejection_rate.values >= 0.8)
        if j == 0:
            mde = pw.true_delta.values[0]
        else:
            x0, x1 = pw.true_delta.values[j - 1], pw.true_delta.values[j]
            y0, y1 = pw.rejection_rate.values[j - 1], pw.rejection_rate.values[j]
            mde = x0 + (0.8 - y0) * (x1 - x0) / (y1 - y0)
    return tab, mde


# ----------------------------------------------------------------------------- 5. bootstrap
def boot_means(x, nboot, rng, chunk=500):
    out = np.empty(nboot)
    for s in range(0, nboot, chunk):
        c = min(chunk, nboot - s)
        out[s:s + c] = x[rng.integers(0, len(x), (c, len(x)))].mean(1)
    return out


def bootstrap_groups(matches, d, nboot, rng, min_n=20):
    """d: per-match bias-corrected D. Resample whole matches within each group."""
    gender = np.array([m.gender for m in matches])
    surf = np.array([m.surface for m in matches])
    masks = {"all": np.ones(len(d), bool), "men": gender == "M", "women": gender == "W",
             "Hard": surf == "Hard", "Clay": surf == "Clay", "Grass": surf == "Grass",
             "Carpet": surf == "Carpet", "fast (Hard+Grass)": np.isin(surf, ["Hard", "Grass"])}
    boots, rows = {}, []
    for k, mk in masks.items():
        if mk.sum() < min_n:
            continue
        boots[k] = boot_means(d[mk], nboot, rng)
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        rows.append({"group": k, "n_matches": int(mk.sum()), "estimate": d[mk].mean(),
                     "ci_low": lo, "ci_high": hi})
    groups = pd.DataFrame(rows)
    comps = []
    for name, a, b in [("men - women", "men", "women"), ("fast - clay", "fast (Hard+Grass)", "Clay"),
                       ("Hard - Clay", "Hard", "Clay"), ("Grass - Clay", "Grass", "Clay"),
                       ("Grass - Hard", "Grass", "Hard")]:
        if a in boots and b in boots:
            diff = boots[a] - boots[b]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            comps.append({"comparison": name, "estimate": d[masks[a]].mean() - d[masks[b]].mean(),
                          "ci_low": lo, "ci_high": hi, "p_one_sided(diff<=0)": (diff <= 0).mean(),
                          "CI_excludes_0": bool(lo > 0 or hi < 0)})
    return groups, pd.DataFrame(comps)


# ----------------------------------------------------------------------------- synthetic data
def make_synthetic(n, delta, rng):
    out = []
    for i in range(n):
        N = int(rng.integers(70, 220))
        svr, s = [], int(rng.integers(0, 2))
        while len(svr) < N:
            svr += [s] * int(rng.integers(4, 8))
            s = 1 - s
        svr = np.array(svr[:N], dtype=np.int8)
        q1, q2 = rng.normal(0.63, 0.04, 2).clip(0.45, 0.8)
        w = simulate_points(svr, q1, q2, delta, 1, rng)[0]
        out.append(Match("syn%d" % i, "M" if rng.random() < .5 else "W",
                         str(rng.choice(["Hard", "Clay", "Grass"])), svr, w))
    return out


# ----------------------------------------------------------------------------- plots
def make_plots(out, T_null, res, sim_tab, groups, comps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ax[0].hist(T_null[:, 0], bins=40, color="#9db4c0")
    ax[0].axvline(res["D"]["observed"], color="crimson", lw=2, label="observed")
    ax[0].axvline(0, color="k", ls=":", label="naive null (0)")
    ax[0].set(title="Shuffled null of T vs observed", xlabel="T = mean[P(win|won) - P(win|lost)]")
    ax[0].legend()
    if sim_tab is not None:
        s = sim_tab[sim_tab.true_delta > 0]
        ax[1].errorbar(s.true_delta, s.rejection_rate, yerr=1.96 * s.mc_se, marker="o")
        ax[1].axhline(0.8, color="gray", ls="--")
        ax[1].axhline(0.05, color="gray", ls=":")
        ax[1].set(title="Power curve (alpha=.05)", xlabel="true effect  Δ=P(win|won)-P(win|lost)",
                  ylabel="rejection rate")
    g = groups.iloc[::-1]
    ax[2].errorbar(g.estimate, range(len(g)), xerr=[g.estimate - g.ci_low, g.ci_high - g.estimate], fmt="o")
    ax[2].set_yticks(range(len(g)))
    ax[2].set_yticklabels(g.group + " (n=" + g.n_matches.astype(str) + ")")
    ax[2].axvline(0, color="k", ls=":")
    ax[2].set(title="Bias-corrected effect, 95% bootstrap CI", xlabel="Δ")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "hot_hand_summary.png"), dpi=140)


# ----------------------------------------------------------------------------- main
def tonum(o):
    if isinstance(o, dict):
        return {k: tonum(v) for k, v in o.items()}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="tmcp_data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--synthetic", type=int, default=0, help="use N synthetic matches instead of TMCP")
    ap.add_argument("--synthetic-delta", type=float, default=0.0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--min-points", type=int, default=50)
    ap.add_argument("--B", type=int, default=1000, help="permutations for the main test")
    ap.add_argument("--nboot", type=int, default=5000)
    ap.add_argument("--power-matches", type=int, default=200)
    ap.add_argument("--power-reps", type=int, default=200)
    ap.add_argument("--power-B", type=int, default=199)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0, .01, .02, .03, .04, .06, .08, .10])
    ap.add_argument("--quick", action="store_true", help="small settings for a smoke test")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    if a.quick:
        a.nboot, a.power_matches, a.power_reps, a.power_B = 1000, 60, 60, 99
        a.deltas = [0, .02, .04, .08]
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    if a.synthetic:
        matches = make_synthetic(a.synthetic, a.synthetic_delta, rng)
    else:
        if a.download:
            download(a.data_dir)
        matches = load_matches(a.data_dir, a.min_points)
    print("matches: %d (M=%d, W=%d), points: %d" % (
        len(matches), sum(m.gender == "M" for m in matches), sum(m.gender == "W" for m in matches),
        sum(m.n for m in matches)))
    print("surfaces:", pd.Series([m.surface for m in matches]).value_counts().to_dict())

    print("\n[2] Shuffle verification (real vs shuffled)")
    ver = verify_shuffle(matches, rng)
    print(ver.round(4).to_string())
    ver.to_csv(os.path.join(a.out, "shuffle_verification.csv"))

    print("\n[3] Permutation tests")
    print("pooled:", {k: round(v, 4) for k, v in pooled_conditional(matches).items()})
    results = {}
    for mode in ("stratified", "joint"):
        res, T_null, per_match = permutation_test(matches, a.B, rng, mode)
        results[mode] = res
        print(" null =", mode)
        for k in KEYS:
            r = res[k]
            print("   %-9s obs=%.5f null=%.5f(sd %.5f) corrected=%+.5f z=%+.2f p(one)=%.4f p(two)=%.4f" % (
                k, r["observed"], r["null_mean"], r["null_sd"], r["bias_corrected"], r["z"],
                r["p_one_sided_pos"], r["p_two_sided"]))
        if mode == "stratified":
            main_null, main_res, d_match = T_null, res, per_match

    print("\n[5] Bootstrap (whole matches), effect = bias-corrected D (stratified null)")
    groups, comps = bootstrap_groups(matches, d_match, a.nboot, rng)
    print(groups.round(4).to_string(index=False))
    print(comps.round(4).to_string(index=False))
    groups.to_csv(os.path.join(a.out, "bootstrap_groups.csv"), index=False)
    comps.to_csv(os.path.join(a.out, "bootstrap_comparisons.csv"), index=False)

    print("\n[4] Simulation study: bias, Type I error, power")
    sim, mde = simulation_study(matches, a.deltas, a.power_reps, a.power_B, rng, n_sub=a.power_matches)
    print(sim.round(4).to_string(index=False))
    print("Minimum detectable effect (power>=0.8): Δ=%s  (= boost of %s per point after a win)" % (
        "n/a (>max grid)" if np.isnan(mde) else "%.4f" % mde, "n/a" if np.isnan(mde) else "%.4f" % (mde / 2)))
    est = main_res["D"]["bias_corrected"]
    print("Observed corrected effect Δ=%.4f  ->  %s the MDE" % (
        est, "n/a vs" if np.isnan(mde) else ("ABOVE" if est >= mde else "BELOW")))
    sim.to_csv(os.path.join(a.out, "simulation_study.csv"), index=False)

    json.dump(tonum({"permutation": results, "mde": mde, "observed_corrected_delta": est}),
              open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    make_plots(a.out, main_null, main_res, sim, groups, comps)
    print("\nsaved to", a.out)


if __name__ == "__main__":
    main()
