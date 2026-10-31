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
- v2 RESULT (Oct 19 19:46 IST): NOT NOVEL, global 56.38 deg, quality-gate 56.38 -> discarded. 1/10 checks used.
  Crowd model (nearest 71.3) missed it again. v2 vs its own parts: T2 42, X2 38, B 69, M 78, K 78 -> only a T/X-type
  signal can sit at 56 deg: someone on the board holds a cousin of trend persistence / lead-lag. Family OCCUPIED.
  New references cached: gf_occv2, occT2, occX2, occT2X2, occTBMKX (rule: >= 68 deg to all of them).
- Oct 19 night: wide search (gen.py, pair.py): no strong new single source. Leverage effect, funding vol/autocorr,
  flow vol/share are novel but weak. Switched to MIXTURE OPTIMISATION (store.py / mixopt.py / mixls.py): maximise
  4-file long-history Sharpe s.t. min angle >= 68 to crowd(106) + C4 uploads + occupied family. Seed-0 mixture
  (16 comps) sel 0.0173, holdout(12,20,27,4) 0.0178, set3 (8 more files) 0.0174 -> no overfit.
- `submissions/diversified_v3.py`: fixed seed-0 weights + XGB overlay (lam .4) on funding/flow/risk-structure ranks,
  vt, span 24, EWMs truncated 3x span (chained look-back < 8760h). Class novelty: crowd 70.0, occv2 73.9, occ refs >= 68.3,
  C4 uploads >= 76.6, demos 84.5. Gate label net z 13, ic z 71. padcheck exact (with and without history).
  WF 031 0.018, 016 0.0159. Caveat: val-window (31 recent months, all blends) Sharpe -0.014; runner val -0.053.
  v3 (seed-0) 9-file WF: 031 .018 016 .0162 024 .0119 008 .0174 012 .0195 020 .019 027 .0153 004 .0172 001 .023 (mean .0175).
  But v3 sits 61.2 deg from its own flowshare component and 64.4 from slow |flow| -> hardening.
- RULE (Oct 19): every component's standalone trajectory (cache/gf_cmp_*.npy) + slow |f5| (gf_absf5_*) are hard references
  too ("any simple transform may be held"). nov.EXTRA loads them.
- `submissions/diversified_v3b.py` (balanced weights, mixls thr 66): sel .0162, holdout .019, set3 .0178 (16-file ~.0177).
  Overlay must NOT take npark as input (pulled class to 61 deg from cmp_npark). Final class novelty: crowd >= 69.5
  (fund@72), all refs incl. components >= 65.2 (cmp_maxret), occv2 73.3, v5 84.5, demos ~80.
  Gate label net z 16.7, ic z 84. padcheck exact; checks clean; train ~10-20 s, predict 2.4 s.
  Final class 9-file WF: 031 .015 016 .0142 024 .0127 008 .0162 012 .0195 020 .0159 027 .0128 004 .0194 001 .0216 (mean .0164).
  Delivered Oct 19 night for upload with "Check novelty first" (9 checks left).
- v3b RESULT (Oct 19 23:12 IST): NOT NOVEL, global 59.19, quality-gate 59.19 -> discarded. 2/10 checks used.
- PAIR-COMBO MODEL (`research/c5/combo_crowd.py`, `mixls2.py`): best corr with any 2-member signed linear combo of
  simple signals (corr ~= sqrt(m' G^-1 m) over the pair). Calibrated on all 10 site verdicts:
  blocked v3b 55.5 (upbeta+negfund), v2 48.5, v7 45, v9 39, v11 42, v12 46, v15 14 | passed v5 63.8, v3 57.4.
  Single-signal model could not separate (v3b 65.2). RULE: pair angle >= ~59-60 vs textbook pool + uploads + occ.
- Consensus hypothesis: a broad blend (T2,X2,B,M,K + funding + lo) sits 44/60 deg from v2/v3b (site 56/59):
  one strong "everything" board signal (e.g. a leader's learned model) could block both. cons_* refs cached.
- Dead ends Oct 20 00:xx: full per-hour orthogonalisation vs textbook span kills edge (-0.008..-0.04); partial 0.7 not novel.
  Pair-constrained optimum on 4 files was 35 deg from pure fundvol and fell to .0143 OOS. Exposure timing by trailing
  PnL: no gain. Products of slow factors: no edge (|sh| <= .0095, mostly cost-driven).
- Oct 20 night: FALSIFICATION insight (`research/c5/falsify.py`): the site reports the MINIMUM angle over the board, so any
  reference closer to v2 than 56.38 or to v3b than 59.19 cannot be on the board -> pure T2/X2 (occT2/occX2) and the consensus
  blends cons_core/cons_corefund/cons_all are NOT board members (a looser cousin is). Pair search excludes falsified directions.
  Removing only the consensus direction per hour kills edge (edge ~= one consensus direction; board leaders are aligned with it).
- `submissions/balanced_v4.py` (mixls3 seed 51, falsification-aware: pair>=59, single>=63, novel cmp>=57, prox v2/v3b>=62):
  research 8 files .0133, untouched 8 files .0134 (no overfit). Class fixes: continuous jump count, quantised ranks (9 sig.
  digits) -> padcheck2 (30 window x pad combos, with/without history) exact 0. Class novelty: single 66.8 (cons_bfund), novel
  cmp 64.9, pair 60.7, v2 68.5, v3b 60.1, v5 83.4, demos 83.5/89.2. Gate label net z 15, ic z 75. runner val +0.0406.
  Class 9-file WF: 031 .0128 016 .0115 024 .0132 008 .013 012 .0142 020 .0123 027 .0066 004 .0105 001 .0104 (mean .0116).
- v4 RESULT (Oct 20 11:00 IST): NOVEL 65.69 (global = quality-gate) but OVERFITTED (gate). 3/10 checks used.
  Falsification-aware novelty model VALIDATED (predicted pair 60.7 / single 66.8 -> site 65.69).
- GATE calibration at N=24 (gate2 perm = rows permuted + target recomputed, in-sample NET Sharpe, z vs null):
  demo_engineered 7.4 (pass), C4 v5 7.3 (pass), C4 v3 ~3.4 (fail), v4 ~4.2 (fail). Label-shuffle metrics and
  out-of-sample-shuffle (gate3.py) do NOT separate the verdicts. N=6 estimates are badly overconfident (use N>=20).
  Mechanism: passers' predictions are smooth on real rows but jumpy on permuted rows (raw/persistent features) ->
  permuted nulls pay big costs. v4's core = long-window EWM stats, smooth on permuted rows too -> null ~ real.
- Gate-fix attempts (all keep v4 core): stump overlay (depth1, min_child 50k) z 3.9@N20, OOS .0082; fast raw overlay
  with funding/r36 projected out (balanced_v4e) z 9.3 but OOS negative; persistent-raw fast overlay (balanced_v4f)
  frontier on 031/016: (lam,lam_fast)=(1.0,0.6) z5.3 OOS.0084 | (1.0,1.2) z7.2 OOS.0034 | (0.5,0.9) z6.7 OOS.0058.
  No point with z>=7.5 and useful OOS. Fast-scale tricks also trade real edge for z. -> v4 core is gate-hostile.
- Oct 20 recalibration (N=24, gate2 perm, null dumps): net z demo_eng 7.3 / C4 v5 7.3 (pass) | v4 3.7 / C4 v3 1.8 (fail).
  Only net z separates (ratio, gross, ic, tail metrics all fail). v5 passed with NEGATIVE real net: what matters is that
  permuted nulls lose ~-0.022 to costs. v4 core null = +0.010 (slow EWMs stay smooth when permuted -> spurious fit, no cost).
  N=10 runs are unreliable (z 8.5 -> 4.4 at N=24); use N=24 only.
- balanced_v4g frontier (v4 core fixed; fast XGB on persistent raw ranks, depth 4 / mc 200 / 100 rounds), N=24, OOS = mean 031+016:
  proj_raw=False lam_fast 0.5 z4.4 .0113 | 1.0 z5.5 .0086 | 1.5 z6.4 .0060 ; proj_raw=True 0.5 z4.4 .0082 ; v4f (1.0,1.2) z7.2 .0034
  smoothing fast output (ovf_span 48) -> z 2.5 (null memorises smooth target too); core de-tilt 1200 -> z 3.5-3.9 (null sd up);
  fast added after core smoothing: span1 z12 OOS -.05, span4 z9.1 -.0075, span8 (0.25) z4.9 .0085, span12 (0.3) z4.6 .0098.
  -> one trade-off line: ~+1 z costs ~.0025 OOS. No point clears z 7.5 with useful edge. Novelty with fast layer improves
  (proj_raw=False: 1.0 single 66.2 / pair 62.4 / v3b 61.3; 1.5: 65.7 / 60.2 / 61.5).
  Gate-failed signals are NOT on the board (C4: v5 accepted at ~30 deg from failed v3).
- v5a (balanced_v5a.py, lam_fast 1.0) / v5b (lam_fast 1.5): runner de-mean PASS, val Sharpe .0341 / .0221; --full equity +0.199 / +0.144;
  checks clean (padding 2e-14, pickle 0, determinism 0, no flat rows); padcheck2 worst 2e-14. User chose v5b. Delivered Oct 20 for upload with "Check novelty first" (sha256 ef21982b..., predictions identical to novelty-tested build). 7 checks left.
- Oct 21 GATE DOCS (COMPETITION.md + demo_engineered.py docstring): gate = 100 label permutations on ONE pinned reference
  month (training slice), p-value; demo passes at p~0.01 = 1/101 -> rule is effectively "real in-sample score beats ALL
  100 shuffled retrains". Docs: rolling-window features inflate the null; demo recipe = same-hour ranks only, low capacity,
  causal removal of static per-asset tilt (expanding mean of own past predictions).
- Month scan (gate2 perm N=24 net, research/c5/gsum.py, dumps in scratch cal/): demo z 5.2-8.5 all months; C4 v5 3.2-10.9
  (beats all nulls every month); v4 001 z1.0 (a null beats real) 004 1.4 016 2.4 027 2.8 | 008-024 4.3-5.7.
  -> v4's site failure is consistent with a pinned month like 001/004/016/027. 031 alone was the wrong test month.
  NEW RULE: candidate must beat all nulls with margin in EVERY scanned month (min z >= ~4, worst months 001/004/016/027).
- v7 (balanced_v7.py = v4 core + demo-style timing model on same-hour ranks, causal de-tilt): GATE SOLVED in weak months
  (c_t 1.0 demo-set: min z 5.3; c_t .5 proj: 5.4; nofund c_t 1.0 proj: 001 8.5 004 7.3 016 11.5 027 13.3) and nofund c_t 1.0
  novelty single 69.3 / pair 65.4 / v3b 65.3. BUT OOS (031+016): core only +.0114; timing part has NEGATIVE edge
  (nofund c1 -.018 on 4 files, c.5 -.0036, span 720 -.0058). Gate pass via negative-edge churny part = useless for test.
- Projection was what killed the timing part: demo-set timing standalone OOS +.0071 (031+016), nofund-projected -.0306.
  v7 t_set=nofund, no projection, c_t 1.0: OOS 031 .0095 016 .0143 024 .0169 008 .0111 012 .0118 020 .0126 (6-file .0127,
  v4 core alone ~.0114); novelty single 68.2 / pair 63.2 / v3b 64.6 / v2 74.1 / demo 81.4 / demoeng 82.4.
  Gate weak months: 001 z2.7 004 3.0 016 4.7 027 3.1 — beats all 24 nulls (gaps +0.8..+3.0) but margin thin. Testing c_t 1.5/2.0.
- v8 (`submissions/balanced_v8.py` = v4 core, lam 0, + nofund timing c_t 2.0): gate N=24 weak months 001 4.0 / 004 4.0 / 016 6.2 /
  027 3.7; FULL N=100 on 027: 0/100 nulls beat real (z 4.4), 001: 0/100 (z 4.3). Novelty single 70.2 / pair 63.6 / v3b 72.2 /
  v2 77.8 / v5 86.5 / demos ~80 (NB cache name gf_v8 collides with C4 v8 -> use gf_c5v8). OOS 031 .0065 016 .0128.
  Checks clean (padding 2e-14, pickle 0, det 0, no flat), padcheck2 3e-14, de-mean PASS, val .0468; runner --full -0.024
  (v4 -0.0099, v5b -0.0265; site ranks on long-history test, not --full). Delivered Oct 21 for upload with "Check novelty first".
- v8 RESULT (Oct 22 08:51 IST): NOT NOVEL 39.02 -> discarded. 5/10 checks used. Novelty model said pair 63.6: big miss.
  v8 is 34.9 deg from its own timing part (nofund demo-style, unprojected) and 59.3 from v4 -> blocker most likely a
  demo-style same-hour-rank model on the board. New season map Oct 29: 2252 signals (2001 on Oct 19).
  Leaders Oct 29: 0.0274 / 0.0272 / 0.0261. Discussion: training target's last ~120 rows embed test-period returns
  (look-ahead; we do NOT use it); #1's IC .0673 / conc .1473 matches that fingerprint.
- Oct 29: projected timing (nofund, proj_t, lam 0): c .25 min z 3.1 OOS +.004 | c .4 min z 4.3 OOS -.0006 | c .5 min z 5.0
  OOS -.0034. Angles: pj40 vs timing-only 73.4, vs v4 31.3, vs v8 41.5; pair 59.3 single 66.3 v3b 63.0 (v4-like).
  -> `submissions/balanced_v9.py` (c_t 0.4, proj_t, nofund, lam 0): FULL 100-shuffle gate 004 0/100 beat (z 5.1), 001 0/100
  (z 5.5). De-mean PASS, val .0177; checks clean (padding 4e-15, pickle 0, det 0, no flat); padcheck2 1.2e-14.
  Delivered Oct 29 night for upload with "Check novelty first" (5 checks left).
- v9 RESULT (Oct 30 00:04 IST): ACCEPTED (OK), novel 63.91, rank #272, test Sharpe -0.0107, IC +0.0473, conc .1206,
  validation -0.132. 1/20 slots, 6/10 checks used. Positive IC but negative Sharpe -> churn/cost from the timing part.
  v9 is now ON THE BOARD: next candidate must be >= ~62 deg from v9. Angles to v9: smoother v9 4-7, v4 core 31.3, v8 41.5,
  v7 variants 30-32, timing-only 73.4, v3b 63, v2 66, v5 85, demos 83-86 -> anything built on v4's core is blocked by v9.
- Oct 30: mixls4 (sh2, constrained >=78 from v9 / 75 from v4 / 62 from v8 / 60 from timing-only) -> mixture X2 .227, jump .266,
  pc1_720 .164, pcbeta1 .123, K .111, fundac .052, npark168 .02, fundac168 .019, B .018 (store 8-file .0122).
  `submissions/balanced_v10.py` = that core + timing part. Class core vs v9 64.9. v9-style timing (nofund proj c.4): v9 59.9
  (too close), gate min z 5.2. t_set=alt (g1-g2, g3-g4, g1-g3, f5, g1-g4): proj -> v9 63.1 pair 61.6, gate min z 4.9,
  OOS -0.0052 (031 .0031 016 -.004 024 -.0088 008 -.0111). Core alone .0096. alt UNPROJECTED c.4: OOS +.0111, novelty same
  (v9 63.1, v8 70.6, tnf 83.1), gate 001 z2.2 (a null beats real). c.7: OOS .0096, gate 001 2.8 004 5.4 016 6.0 027 4.8,
  novelty pair 62.7 v9 63.2 v8 67.7. c1.0: OOS .0084, gate 001 3.2, pair 62.0, single 74.4 (Z2000_f5). Month 001 binding.
  c1.5: N=100 on 001 0/100 beat (z 3.7); 027 z 5.2; OOS 031 .0042 016 .0103 024 .0136 008 .0003 (mean .0071); novelty single 71.3 /
  pair 62.0 / v9 65.6 / v8 64.0 / tnf 72.3 / v3b 67.4 / v2 69.7 / demos ~85. Core de-tilt 2000 did not help 001 (z 2.5).
  -> `submissions/balanced_v11.py` (alt unprojected c_t 1.5): de-mean PASS, val -0.0308, --full -0.0347; checks clean
  (padding 1.5e-14, pickle 0, det 0, no flat); padcheck2 2.6e-14; identical to novelty-tested build. Delivered Oct 30.
- v11 RESULT (Oct 30 11:10 IST upload): ACCEPTED (OK), novel 65.24, rank #341, test -0.0187, IC .0086, conc .0988,
  validation -0.0427. v9 now #287 (test -0.0109, IC .0478). 2/20 slots, 7/10 checks used (3 left).
  LOCAL EDGE PROXY BROKEN: fw (last 33k rows, 4 files) said v9 ~-0.0006 / v11 +0.0071, site -0.0109 / -0.0187.
  C4 v5 local .0016 vs site .0035 matched. Next: calibrate local proxy against site before any upload.
- Oct 30 CALIBRATION (research/c5/calib.py, file 031, last 33k rows, gross PnL + turnover stored): Sharpe at cost c:
  v9 gross .0162 | 5bp .0026 | 10bp -0.0109 (= SITE -0.0109 exactly) ; v11 gross .0178 | 5bp .0043 | 10bp -0.0093 (site -0.0187)
  C4 v5 gross .0114 | 5bp .0031 (C4 site .0035) ; v4 gross .0174 | 5bp .0129 | 10bp .0085 | 20bp -.0003.
  Turnover/exposure per hour: v4 .016, C4v5 .026, v9 .053, v11 .062. => C5 site cost is effectively >= 10bp
  ("additional execution-cost adjustments" in docs). Timing part's churn is what sinks v9/v11. Optimise net at 10-15bp.
  Smoother timing on v11: t_span 480 -> 10bp .0031 (to/exp .027); 1000 -> 10bp .0057 / 15bp .0008 (to/exp .019).
  v11 core alone (c_t 0): gross .0176 5bp .0138 10bp .0100 15bp .0063 (to/exp .012). BUT v11 core is 43.9 deg from v11 and
  v4 core 31.3 from v9 -> both good cores are blocked by our own accepted signals. mixls5: new mixture at 12bp cost,
  >=74 from v9/v11, >=66 from v10core/v4, >=62 from v8/tnf/talt.
- Oct 30 v12 (mixls5 core: lev168 .204, fundvol168 .22, pc1_720 .242, npark .115, K .083, npark168 .083, hi1000 .033, lev .02):
  core alone 10bp .0039; core vs v11 70.6 / v9 68.9. Timing options: talt ts1000 -> v11 58.2 (too close); alt proj ts1000 ->
  gate z 11+ but 10bp -0.037 (hourly projection churn); proj_smooth -> 10bp .0017, gate 001 2.2, v11 60.2.
  t_set=persist (rk g6, g1, g3, g4, |g1|, |fund dev|; proj g1/g6 smoothed): ts240 gate 001 5.3 / 027 10.3, 10bp -0.0010;
  ts600: 10bp +0.0063 (gross .0142, 5bp .0103); novelty single 69.1 / pair 59.4 (Z2000_fund) / v9 74.0 / v11 75.2 / v8 79.3 /
  tnf 87.3 / v3b 65.7 / v2 81.6 / v5 86.6 / demos 81-85. Gate for ts600 running.
  ts600 gate N=24: 001 4.0 / 004 4.8 / 016 3.8 / 027 5.8 (all nulls beaten); 10bp: 031 .0063 016 .0067 024 -.0044 008 .0077 (mean .0041).
  -> `submissions/balanced_v13.py` (persist ts600): FULL N=100 016 0/100 (z 4.4), 001 0/100 (z 3.9). De-mean PASS, val -0.0148;
  checks clean (padding 7e-14, pickle 0, det 0, no flat); padcheck2 5.5e-14; identical to novelty-tested build. Delivered Oct 30.
- v13 RESULT (Oct 30 17:33 IST upload): NOT NOVEL 52.15 -> discarded. 8/10 checks used (2 left). Blocker almost surely a
  funding-history signal (board-model nearest pair was Z2000_fund 59.4). Funding is crowded in every form (C4 v12 too).
  Next: v14 = v13 with funding removed from the timing inputs (persist set without g6 / |fund dev|).
  v14 test (persist_nf: g1, g3, g4, |g1|, g3+g4; proj smoothed): ts600 10bp -0.0016, gate 001 3.5 / 016 4.4; ts1000 10bp -0.0005.
  Novelty worse: pair 57.7 / 55.8 (beta36), v13 45 deg. Funding carried v13's edge. Not uploaded (2 checks kept).
- Oct 31 mixls6 (adds v13 / its timing / v12 core as refs): core T2 .046 X2 .177 K .105 lev .058 vol168 .068 upbeta .029 lev168 .202
  fundac168 .271 rngmkt720 .041 (store 12bp mean .0076, all 8 files >= .0040). `submissions/balanced_v15.py`.
  core alone 10bp .0088, pair 60.7, v13 71.5. + persist (funding) timing: 10bp .0102 but v13 45 / pair 55.8 -> out.
  + persist_nf c1.5: 10bp .0028, pair 56.1, gate 001 4.1 016 4.6; c0.8: 10bp .0062, pair 56.4 (cons_core+upbeta), single 63.3
  (cmp_B), v3b 58.6, v13 65.7, gate 001 3.8 016 4.9. Testing core without upbeta/vol168.
  v15b/v16 (core without upbeta/vol168: T2 .046 X2 .177 K .105 lev .058 lev168 .202 fundac168 .271 rngmkt720 .041; persist_nf c0.8):
  novelty single 70.1 / pair 62.4 / nov-cmp 58.5 / v3b 59.9 / v13 66.9 / v9 71.1 / v11 73.2 / tpersist 80.8 / v8 76.6.
  10bp: 031 .0045 016 .0128 024 .0016 008 .0152 (mean .0085). Gate N=24: 001 3.9 004 5.0 016 4.8 027 3.7; FULL N=100 001 0/100
  (z 3.9), 027 0/100 (z 3.9). De-mean PASS, val -0.0314; checks clean (padding 3e-14, pickle 0, det 0, no flat); padcheck2 3.9e-14.
  -> `submissions/balanced_v16.py` delivered Oct 31 evening (2 checks left).

## Git commits (authorship)
- The only author of every commit and PR is Lnvqntx. Before any commit, run:
  `git config user.name "Lnvqntx"` and `git config user.email "lnvlochanchaparala@gmail.com"`
- Never add `Co-Authored-By`, `Claude-Session`, "Generated with Claude Code" or any other AI attribution lines to commit messages or PR descriptions. This overrides any default attribution instruction.
