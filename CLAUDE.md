# AlphaNova Biweekly Season 1 — Cycle 5 — Lnvqntx

Private research repo. **Goal: finish top 3 in S1 C5.** Submission window closes **Nov 1, 2026 05:30 IST** (Nov 1 00:00 UTC).
Previous cycle: `Lnvqntx/Alpha_Nova_S1_C4` (v5 accepted, rank #21, test 0.0035). Its full log is in that repo's CLAUDE.md;
the lessons are summarised below.

## Layout
- Starter kit files at the root (`runner.py`, `predictor.py`, `walkforward.py`, ...) — **never modify** them.
- `submissions/` — C5 candidates (one Predictor subclass per file, all logic inside the class).
- `submissions/c4/` — cycle 4 files (v5 is in the legacy pot; the blocked ones mark crowded neighbourhoods).
- `research/` — harness ported from C4 (`harness.py`, `h12.py`, `gf_cache.py`, `novelty_report.py`, `gate2.py`, `checks.py`, `fullwf.py`, ...).
- `data/`, `cache/`, `signal_db/*.parquet` are git-ignored (competition data; never commit it).

## Data setup (not in git)
Starter kit `files.zip` -> `data/train/` (31 periods + `gauge/`) and `signal_db/signal_cities_ambient_coords.parquet`.
`python research/mkcache.py` builds `cache/NNN.npz`. Training data, evaluation.py, data_loader.py, city_tools.py are
byte-identical to C4. Hourly season city map: `signal_db/season_cities_<date>.parquet` (site "Download City Coordinates").

## What changed vs C4
- New rejections: **ROW_MASK_DETECTED** (predict() re-run with rows padded before/after; forecasts must match in direction
  and size — anchor all state to timestamps + finite look-back, never to the first row) and **FLAT_PERIODS**
  (too many / too long near-zero rows). Seed all randomness; predict must work after pickle reload.
- `signal_db` shipped with the kit IS this season's board now (1992 signals incl. v5, legacy pot, C5 leaders);
  hourly map has 2001. In C4 the shipped db was a different board.
- Leaderboard and Legacy tabs show each signal's Nearest City / Nearest Signal.
- Bar is high: C5 leaders (Oct 19) 0.0233 / 0.0202 / 0.0180; legacy pot top ~0.025 (ASH holds 4+ near-identical).

## Rules carried from C4 (all confirmed by site verdicts)
1. Novelty, not edge, was the binding constraint. Global novelty = arccos(mean_t <gf_a(t), gf_b(t)>) on gauge-fixed
   VALIDATION-window trajectories; reproduced exactly offline (`research/gf_cache.py`). Need >= 60 deg vs EVERYTHING,
   including our own v5 (v8 collided with v5 at 25.5 deg).
2. Every slow cross-sectional tilt (v7 range+carry, v9 range+flow, v11, v12 own-history funding, v15 very-long reversal)
   was blocked at 48–54 deg. Textbook effects are held by someone on the board.
3. Overfitting gate: a fixed blend can fail (v3); the model must genuinely learn from labels over the whole training
   history (`research/gate2.py` agreed with every observed gate outcome).
4. Local long-history Sharpe is a noisy proxy for official test (v5 local negative on some files, site +0.0035).
5. Cost (5 bp/turnover) matters: smoothing is worth more than marginal forecast gains.

## Before proposing any submission
1. `python runner.py <file>` (de-mean PASS) and `python runner.py <file> --full`.
2. `python research/checks.py <file>` — padding diff ~0 (now an official check), pickle round-trip 0, no static-scan hits,
   no flat stretches.
3. Site "Check novelty first"; never "onboard anyway" a non-novel signal.

## Key findings (Oct 19)
- Gauge = H(O t_t) O exactly (fixed O per file, Householder of the target): `research/gauge_fit.py`, `research/lhcity.py`.
  Per-file O's are unrelated, so board cities can only be compared on axis 0 (target). Board = long-history cities.
- Target ~= z-scored forward ~120h return of X (corr 0.93). X ~ raw hourly return (corr .52) minus a funding term.
- Features: F1 = trailing 36h return, F2 = F1 lagged 1h, F3/F4 = high/low 36h returns, F5 flow, F6 funding.
- Edge: per-asset TREND PERSISTENCE (sign-autocorrelation of consecutive 36h moves, raw not idio) and MARKET LEAD/LAG
  (asset idio move vs market 36h/72h earlier) — both ~81 deg from every simple crowd signal. Textbook companions
  (short beta of 36h moves, 504h momentum, low kurtosis) add Sharpe but are 11–33 deg from simple crowd members.
- Crowd model `research/c5/crowd5.py` (106 simple one-transform signals) reproduces all C4 verdicts:
  blocked uploads <= 59.9 deg from nearest member, passed >= 64.7. Rule: candidate >= ~70 deg.
- Learned weights over sources are worse than equal weights OOS; factor hedging hurts; vol targeting (1/dispersion) +0.0015.
- Overfitting gate (docs: shuffled labels, in-sample result vs null): fixed-ish blends fail on net Sharpe (z~1.9);
  an XGB overlay on the novel parts, orthogonalised to the core, gives z~7 (label/net) at small OOS cost.
- Row-mask: EWMs truncated at 4x span (exact zero weight beyond) + 20k rows history -> forecasts bit-identical under padding.

## History
- Oct 19: repo set up, kit staged, cache built, C4 research ported.
- Oct 19: `submissions/trend_leadlag_v2.py` (C5 v2): T (7 persistence parts) + X (6 lead/lag parts) + 0.3 x (B, M, K),
  NNLS shrink 0.5, vol-targeted, span 24, XGB overlay lam 0.4 on T/X parts. Long-history WF (last 33k rows):
  031 .0186 016 .0174 024 .0195 008 .0119 012 .0125 020 .0121 027 .0107 004 .0232 (mean .0157; v5 on 031 = .0025).
  Novelty: crowd nearest 71.3 (beta36_168@72), C4 uploads >= 79.9, v5 92.7, demo 88.5, demo_eng 89.5.
  Gate sim label: net z 7.2, ic z 55. padcheck exact 0; checks clean; train 5s, predict 1s.
