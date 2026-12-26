# Local high-energy calibration correction

## v1.2.4: refit of groups 219 and 173

The local database `data/HFIRBG_public_data_v1.2.4/HFIRBG.db` was preferred until v1.2.5, which
copies it and records one duplicate acquisition ([DUPLICATE_ACQUISITION_CORRECTION.md](DUPLICATE_ACQUISITION_CORRECTION.md)).
It copies v1.2.3 and replaces the linear (A0, A1) of two single-file groups. The v1.2.3
line table and summary block are carried over as `calibration_lines_v1.2.3.csv` and
`v1.2.3_high_energy_calibration`; they describe that version only. Counts,
live times, names, group assignments and every other group are unchanged. v1.2.3 is
kept and stays usable: pass its path as `db_path` or in `HFIRBG_CALDB`. This is a
new calculation, not a paper-exact reproduction or a public release. Rebuild:

```sh
python3 scripts/correct_calibration_219_173.py
```

| Group | Run name | File | v1.2.3 A0, A1 | v1.2.4 A0, A1 | χ²/dof | Shift at 7631 keV | Shift at 11386.5 keV |
|---:|---|---:|---|---|---:|---:|---:|
| 219 | Cycle492_NE_East | 1078 | 0.0000, 0.699042 | 0.1714, 0.699342 | 1.6/6 | +3.44 ± 0.18 | +5.05 ± 0.29 |
| 173 | TRACK_POS132_58.5 | 831 | −0.9132, 0.700241 | 0.2408, 0.699580 | 2.7/8 | −6.05 ± 0.23 | −9.60 ± 0.36 |

Both carried copied coefficients (see the v1.2.3 list below). v1.2.3 left them because
too few of its lines were usable. `scripts/fit_calibration_lines.cpp` fits each file's
own lines with the v1.2.3 peak model, cuts, channel-1,550 limit and 0.13 keV line
scatter, using Minuit2. It adds the Fe-56 7631 keV single- and double-escape peaks.
Residuals in keV, with the fit's centroid error:

| Line (keV) | 219, v1.2.3 | 219, v1.2.4 | 173, v1.2.3 | 173, v1.2.4 |
|---|---:|---:|---:|---:|
| Eu-152 1112.08 | too weak | | −0.09 ± 0.09 | +0.02 |
| Co-60 1173.228 | −0.67 ± 0.05 | +0.01 | −0.07 ± 0.02 | −0.03 |
| Eu-154 1274.43 | too weak | | +0.13 ± 0.06 | +0.08 |
| Ar-41 1293.64 | −0.79 ± 0.01 | −0.07 | −0.08 ± 0.12 | −0.15 |
| Co-60 1332.492 | −0.75 ± 0.04 | −0.01 | +0.10 ± 0.02 | 0.00 |
| Eu-152 1408.013 | too weak | | +0.13 ± 0.05 | −0.05 |
| K-40 1460.82 | −0.75 ± 0.06 | +0.05 | +0.29 ± 0.05 | +0.06 |
| Tl-208 2614.511 | −1.11 ± 0.28 | +0.18 | +1.41 ± 0.17 | +0.10 |
| Fe-56 7631.18 DEP | −2.69 ± 0.46 | +0.31 | too weak | |
| Fe-56 7631.18 SEP | −3.19 ± 0.21 | +0.04 | +5.25 ± 0.33 | −0.32 |
| Fe-56 7631.18 | −3.61 ± 0.25 | −0.17 | +6.22 ± 0.26 | +0.16 |
| H-1 2223.25 (holdout) | −1.19 ± 0.20 | −0.06 | +0.90 ± 0.27 | −0.05 |
| Eu-152 964.082 (holdout, below channel 1,550) | too weak | | +0.04 ± 0.15 | +0.28 |
| Eu-152 778.901 (holdout, below channel 1,550) | too weak | | +0.12 ± 0.28 | +0.54 |
| 511 (holdout, below channel 1,550) | +0.29 ± 0.02 | +0.68 | +0.02 ± 0.02 | +0.69 |

- **The high-energy anchors are one transition, not three.** Fe-56 7631 keV and its
  escape peaks come from the same gamma ray and share its energy and the 7646 keV
  doublet model. They test the scale at different channels but are not independent
  lines. Neither group has a second independent transition above 3 MeV that passes
  the cuts. The v1.2.3 rule of two anchors above 7 MeV is met only by counting the
  7120 keV escape peak.
- **Excluded lines.** A line needs an area of at least 5 times its error. In group
  219, Al-27 7724 keV has 101 ± 26 counts (3.9). In group 173, the Fe-56 DEP has
  165 ± 39 counts (4.2), and the Al-27 7724 keV fit has no valid covariance.
  The first two still point the same way: −2.8 ± 0.5 and +5.3 ± 0.4 keV on v1.2.3.
- **Precision in group 173.** The errors above are too small at these counts. When
  groups 207 and 43 are thinned to group 173's Fe-56 SEP counts, the centroid scatter
  is 1.4–1.5 times the quoted error for the SEP and 1.2 times for the 7631 keV line.
  Read them as about ±0.5 and ±0.3 keV. The offsets remain more than 10 times larger.
- **Leaving out one line at a time** predicts that line within 0.35 keV (group 219) and
  0.49 keV (group 173).
- **Controls.** The same fit, started from v1.2.2, returns nine of the ten v1.2.3 refits
  within 0.16 keV at 7631 keV; group 210 was not tested. On v1.2.3 the Fe-56 SEP
  reads 0.25 keV RMS in 13 other groups and the DEP 0.32 keV RMS in 10.
- **Limits.** Above 7631 keV the scale is extrapolated. Below channel 1,550 the known
  nonlinearity remains. The refit makes energies there worse: 511 keV now reads
  about 0.7 keV high, as in the other refitted groups.

**Rebuilt with v1.2.4.** The `NE_FACING_EAST` unfold input (file 1078), its isotropic and front
unfoldings and their plots, and the plots of TRACK_POS132_58.5 (file 831). Earlier products are kept.

| Product | Local output (not in Git) |
|---|---|
| Unfold input | `data/unfold_inputs_v1.2.4/NE_FACING_EAST.root` |
| Unfoldings | `analysis/unfold/browser_v1.2.4_iso`, `analysis/unfold/browser_v1.2.4_front` |
| Unfolding plots | `analysis/unfold/runs_v1.2.4` |
| File 831 plots | `analysis/spectrum_plots/track_compare_v1.2.4*.png` |

The other seven unfold inputs, the published unfolded-flux CSVs and products bound to
v1.1.0 do not change.

Measured counts of file 831 change from v1.2.3 by −0.18 % (40–200 keV), +0.28 % (0.2–1 MeV),
+0.05 % (1–6 MeV), −0.30 % (6–11.3 MeV) and −0.8 % (7.6–7.7 MeV); its high-energy peaks move
down 5–10 keV.

Change of `NE_FACING_EAST` from v1.2.2 to v1.2.4 (new/old − 1). File 1078 has the same counts,
live time and calibration in v1.2.2 and v1.2.3, so this is the group-219 refit alone. Input counts
split channels at the band edges; unfolded bands sum 1 keV bins by centre.

| Band (keV) | Input counts | Unfolded, isotropic | Unfolded, front |
|---|---|---|---|
| 40–200 | −0.10 % | −0.03 % | −0.57 % |
| 200–1000 | +0.05 % | +11.2 % | +5.2 % |
| 1000–6000 | +0.06 % | −1.0 % | −0.4 % |
| 6000–11500 | +0.16 % | −0.5 % | −1.1 % |
| 7600–7700 | +0.3 % | +7.0 % | +9.5 % |

The strongest unfolded bin between 7600 and 7660 keV moves from 7628 to 7631 keV in both cases
(Fe-56, 7631.18 keV). Rerunning the v1.2.2 input reproduced both stored v1.2.2 unfoldings
bin for bin.

**The unfolded spectrum is unstable to sub-channel axis shifts.** The unstable bands are
40–200 keV, 7600–7700 keV and, in the isotropic case, 200–1000 keV. Do not quote a change in these
bands between database versions as a flux change. The same holds for the front 500–550 keV
region, which drives the front 200–1000 keV change below.

Method: the same counts (file 1078) were unfolded again with only A0 shifted from its v1.2.4 value; A1
and the response were not changed. One channel is 0.70 keV. Every entry is the band's
percent difference from the unshifted v1.2.4 result. The last column is the v1.2.2 result on that same baseline,
so its sign is opposite to the table above.

| Case, band (keV) | −0.40 | −0.20 | −0.10 | −0.05 | +0.05 | +0.10 | +0.20 | +0.40 keV | v1.2.2 |
|---|---|---|---|---|---|---|---|---|---|
| Isotropic 40–200 | −22.2 | −0.7 | −0.4 | −0.8 | +0.0 | −18.9 | −19.4 | +7.6 | +0.0 |
| Isotropic 200–1000 | −6.9 | +3.1 | +8.1 | −0.4 | +10.5 | +9.1 | +14.9 | +5.6 | −10.1 |
| Isotropic 1000–6000 | +0.7 | +0.1 | −0.2 | −0.0 | +0.2 | +0.5 | +0.3 | +0.5 | +1.0 |
| Isotropic 6000–11500 | +0.4 | −0.4 | −0.4 | +0.1 | −1.1 | −0.9 | −0.9 | −0.5 | +0.5 |
| Isotropic 7600–7700 | −7.9 | −1.6 | −1.3 | +2.2 | −12.0 | −12.0 | −11.8 | −9.1 | −6.6 |
| Front 40–200 | −32.8 | −0.5 | −0.4 | −0.9 | +0.7 | −30.7 | −31.1 | +20.3 | +0.6 |
| Front 200–1000 | −3.4 | +0.1 | +1.4 | +0.1 | −1.3 | −0.2 | +0.7 | −0.8 | −4.9 |
| Front 500–550 | −41.2 | +7.1 | +4.7 | −1.9 | +5.3 | +15.2 | +10.0 | −6.7 | −39.9 |
| Front 1000–6000 | +0.2 | −0.1 | −0.2 | −0.1 | +0.2 | +0.3 | +0.4 | +0.2 | +0.4 |
| Front 6000–11500 | +0.9 | −0.3 | −0.2 | +0.1 | −0.0 | −0.0 | −0.2 | +0.2 | +1.1 |
| Front 7600–7700 | −11.6 | −0.1 | −1.0 | +0.3 | −13.2 | −13.1 | −13.1 | −10.2 | −8.6 |

- **1–6 and 6–11.5 MeV:** no tested shift moves these bands by more than 1.1 %. That covers A0
  shifts of up to 0.40 keV for this file only. The refit also changes A1, and its shift reaches 3.4 keV near
  7600 keV, far outside the tested range.
- **Front 200–1000 keV:** the band integral goes from 0.04201 to 0.04418 Hz/mm² (+5.2 %). The
  500–550 keV part goes from 0.00522 to 0.00868 Hz/mm², which is +8.2 % of the old full band; the rest of the band
  falls by 3.1 % of it. The refit moves the axis at 500–550 keV by +0.39 to +0.41 keV. Shifting A0
  back by 0.40 keV gives 0.00510 Hz/mm² there, close to v1.2.2. The 500–550 keV change is therefore
  axis sensitivity. The same shift gives −3.4 % in the full band against −4.9 % for v1.2.2, so the
  full-band change is only partly reproduced. The +0.40 keV test gave −0.8 % in the full band and
  −6.7 % at 500–550 keV. The reverse-shift interpretation is retrospective.
- **Isotropic 200–1000 and both 7600–7700 keV bands:** the shifts show sensitivity of a size
  comparable to the refit's change. They do not reproduce that change or establish its cause.

**Not changed: groups 1 and 215.** Tl-208 2614.511 keV reads +0.81 ± 0.02 and
+0.96 ± 0.07 keV, but neither group has a usable line above 2.7 MeV. A refit is a
separate decision.

## v1.2.3: per-group linear refit of ten misplaced calibration groups

The local database `data/HFIRBG_public_data_v1.2.3/HFIRBG.db` copies v1.2.2 and replaces the linear (A0, A1) of ten calibration groups
(392 files) whose database calibration places the 6.8–9.7 MeV lines 2.7–10.8 keV
high (group 242: 3.9–4.8 keV low) and the 11386.5 keV Ni-59(n,γ) line 5–14 keV
high where it is measurable. Counts, live times, start
times, names, calibration-group IDs and names, file-to-group assignments and every
other group are unchanged. This is a new calculation, not a paper-exact
reproduction or a public release. Rebuild (about 2.5 minutes, one process):

```sh
python3 scripts/correct_high_energy_calibration.py
```

The script sums each calibration group whose range reaches 9.9 MeV (256 groups,
1,013 files) on raw channels and fits every reference line with a Gaussian plus a
free low-side tail on a linear-plus-step background, using a Poisson likelihood.
Fourteen groups have a usable line below 2.7 MeV and at least two at 7–9.7 MeV.
A group is corrected when any of its 7–9.7 MeV lines reads more than 1 keV off on
v1.2.2 energies. Each corrected group gets its own weighted linear fit, E = A0 +
A1·channel (1-based channels, as in `browser.py`). The fit uses only lines at or
above channel 1,550:
- Eu-152 1112.08 and 1408.013 keV, Eu-154 1274.43 keV, Co-60 1173.228 and
  1332.492 keV, Ar-41 1293.64 keV, K-40 1460.82 keV and Tl-208 2614.511 keV;
- Fe-56 7631.18 keV (fitted with 7645.58 keV) and Al-27 7724.034 keV;
- Ni-58 8998.63 keV and Cr-53 9718.79 keV, with their single- and
  double-escape peaks (E − 510.999 and E − 1021.998 keV).

The 11386.5 keV FEP, SEP and DEP, which identified the problem, are never fitted.
Neither are 6809.61 keV, 2223.25 keV, and every line below channel 1,550: 140,
198, 511, 779 and 964 keV, and in group 210 (A1 0.892) also 1112–1332 keV. They are holdout lines only. A 0.13 keV per-line scatter,
chosen so that the anchor fit has χ²/dof = 1, is added in quadrature to the
statistical centroid errors.

| Group | Run name | Files | v1.2.2 A0, A1 | v1.2.3 A0, A1 | Anchor RMS v1.2.2 → v1.2.3 (keV) | 11386.5 keV FEP v1.2.2 → v1.2.3 (keV) |
|---:|---|---:|---|---|---|---|
| 8 | Cycle490C_shutdown | 192 | −0.7888, 0.700049 | 0.1721, 0.699527 | 3.95 → 0.20 | +8.32 → +0.78 |
| 10 | Cycle491_start | 192 | −0.5399, 0.699819 | 0.1637, 0.699482 | 2.48 → 0.20 | +5.41 → +0.63 |
| 43 | Cycle490C_MIF_reactor_optimized_11.5MeVrange | 1 | −0.9132, 0.700241 | 0.1713, 0.699588 | 4.75 → 0.26 | +10.02 → +0.48 |
| 169 | Cycle490C_MIF_off_axis | 1 | −0.7888, 0.700049 | 0.1809, 0.699559 | 2.62 → 0.09 | not fitted |
| 207 | TRACK_POS55_48 | 1 | −0.9132, 0.700241 | 0.2523, 0.699487 | 5.49 → 0.30 | not fitted |
| 210 | Cycle490C_MIF_reactor_optimized_14.6MeVrange | 1 | −1.6038, 0.893146 | 0.0100, 0.891966 | 8.63 → 0.33 | +13.91 → +0.46 |
| 242 | position_scan_5_HB4_DOWN_39 | 1 | 0.0000, 0.699042 | 0.1227, 0.699387 | 3.13 → 0.12 | not fitted |
| 291 | Cycle490C_MIF_off_axis_3 | 1 | −0.7888, 0.700049 | 0.1688, 0.699550 | 2.13 → 0.08 | not fitted |
| 300 | Cycle492_PROSPECT_down | 1 | −0.8847, 0.699852 | 0.1165, 0.699347 | 2.31 → 0.18 | not fitted |
| 326 | Cycle490C_MIF_off_axis_2 | 1 | −0.7888, 0.700049 | 0.1933, 0.699581 | 3.32 → 0.18 | +7.79 → +1.16 |

"Not fitted" means the line failed the fit-quality cuts in that group.
`corrections.csv` lists every changed file with its group, the old and new
coefficients, the lines used, the anchor residual RMS before and after, and the
11386.5 keV holdout residual. `calibration_lines.csv` holds every fitted
centroid with its role, its v1.2.2 residual and the residual under each candidate
model. `summary.json` records the rule, the lines, the source and output
digests and the holdout comparison.

**Holdout comparison.** RMS residuals in keV over the 14 measurable groups. For
the four unflagged groups (4, 7, 91, 101), v1.2.3 keeps v1.2.2.

| Lines | Flagged groups, lines | v1.2.2 | v1.2.3 | Unflagged groups, lines | v1.2.2 = v1.2.3 |
|---|---:|---:|---:|---:|---:|
| Below channel 1,550 (140–964 keV; 140–1332 keV in group 210; holdout) | 34 | 0.28 | 0.73 | 11 | 0.76 |
| Anchors 1.1–2.7 MeV | 55 | 0.27 | 0.09 | 17 | 0.24 |
| Anchors 7.6–9.7 MeV | 49 | 6.25 | 0.29 | 20 | 0.32 |
| 6809.61 keV (holdout) | 5 | 5.00 | 0.19 | 2 | 0.30 |
| 11386.5 keV FEP (holdout) | 5 | 9.52 | 0.75 | 2 | 0.85 |
| 11386.5 keV SEP (holdout) | 7 | 9.05 | 0.54 | 2 | 0.83 |
| 11386.5 keV DEP (holdout) | 3 | 8.70 | 0.41 | 2 | 0.91 |

After correction the flagged groups match the unflagged groups (for example 7 and
91) at every energy. The unflagged groups' 11386.5 keV residuals may be optimistic:
the legacy line list in `scripts/calibrate_spectra.py` includes 11386.5 keV.

**Rejected alternatives.** These are also computed by the script, over all 14 groups:
- Refitting all 14 groups changes the 11386.5 keV FEP RMS only from 0.75 to 0.72 keV.
- Adding a shared quadratic term per acquisition setting, fitted on the same
  anchors, makes the holdout worse: FEP 1.61, SEP 1.23, DEP 1.04 keV. Below
  9.7 MeV its curvature has the wrong sign for 11.4 MeV.
- A piecewise model that kept v1.2.2 below about 1.3 MeV also matched the holdout
  (FEP 0.76 keV) and left the low channels unchanged. It needed a schema change,
  and every consumer that assumes energy = A0 + A1·channel would have had to
  follow, so it was not adopted.

**Cause.** There are two effects:
- **A common low-channel nonlinearity.** Relative to a linear fit through
  1.17–9.7 MeV, every measurable group reads high below about channel 1,500: by
  +1.2 keV at 140 keV (channel ~200), +0.67 keV at 511 keV, +0.34 keV at 779 keV,
  +0.22 keV at 964 keV and 0.0 keV from 1112 keV (channel ~1,550) upward. The
  group-to-group scatter is 0.03–0.11 keV. Group 210, at the other gain (A1 0.892),
  bends at the same channels, so the bend is in the channel domain: an MCA integral
  nonlinearity of about 1.5 channels below channel ~1,500. Above it the response is
  linear to about 0.2 keV up to 9.7 MeV, including the 5.8–6.7 MeV escape peaks.
  Within groups the 511 keV centroid scatters by 0.02–0.03 keV per file, so no
  group mixes gain periods.
- **Calibrations extrapolated from low lines.** The flagged groups' v1.2.2 slopes
  agree, within −0.04 to +0.05 % (group 242: −0.14 %), with a linear fit to their
  lines below 1.5 MeV.
  That fit follows the bend and is about 0.06 % too steep for the rest of the
  range. Extrapolated to 16,384 channels, it gives the 5–14 keV error. The
  unflagged groups' slopes match the 6–9.7 MeV gain instead, within 0.06 %.
- **Extra fit error in group 210.** Its v1.2.2 slope also exceeds its own low-line
  fit by 0.05 %. About a third of its 13.9 keV error at 11.4 MeV is fit error on
  low anchors, beyond the extrapolated bend.
- **Copied coefficients.** The legacy `calibrate_nearby_runs` in
  `src/utilities/util.py` copies one fitted (A0, A1) to every calibration group
  within ±dt on the same detector configuration (`scripts/calibrate_spectra.py`
  uses 2 days). That is why groups 8, 169, 291 and 326, and groups 43 and 207,
  shared coefficients in v1.2.2. Their measured corrections differ by 0.7–1.6 keV
  at 11.4 MeV, so v1.2.3 fits every group separately.

The database does not record which lines each group was calibrated on, so the
procedure is inferred from the slopes.

**Known residual.** The low-channel nonlinearity is common to the whole database
and is not corrected. Below channel ~1,500, energies in the corrected groups now
read +0.2 to +1.2 keV high, as they already did in the other linearly calibrated
high-range groups. In the flagged groups this is a change: v1.2.2 had followed the
bend there (RMS 0.28 keV against 0.73 keV now).

**Uncorrected groups that share a corrected group's v1.2.2 coefficients.** Each
was copied from another run and has too few lines to refit. They keep v1.2.2
(v1.2.4 later refits groups 173 and 219):
- groups 1 and 215 (PostCycle490C MIF sequence and nominal; 34 files, 307 h),
  which share set 8/169/291/326;
- 8 groups (PreCycle491 MIF 15-minute sequence and Cycle 491 power steps;
  91 files), which share group 10's set;
- 34 TRACK_POS groups (34 files), which share set 43/207;
- 11 groups (position scan 5 and 10 points, Cycle492 Co-60 calibration and
  Cycle492_NE_East, including unfold input file 1078; 11 files), which share
  group 242's set.

Given the copied-coefficient spread, their high-energy error is probably similar
to their partners', but it is not measured. Do not sum them with corrected groups
above about 1 MeV. `summary.json` lists their IDs.

| Consumer | New effect from v1.2.2 | Action |
|---|---|---|
| Table 8, file 1042 (group 210) | The paper-facing and phase-2 workflows bind released v1.1.0 by digest and are unchanged. On v1.2.3 the lines move 7.6–13.9 keV down onto their nominal energies inside the ±26 keV windows. Raw window-count ratios change by −1.9 to −5.8 % (11386.5 keV FEP/SEP −3.5 %, FEP/DEP −5.8 %). | No paper change; the published uncertainties are ≥12 %. Rerun phase-2 only by user decision: its ~3 % conditional uncertainties are comparable to the shift. |
| Unfold input, MIF on, file 109 (group 43) | Measured counts: 40–200 keV +0.11 %, 0.2–1 MeV +0.16 %, 1–6 MeV +0.06 %, 6–11.5 MeV −0.28 %, 7.6–7.7 MeV +1.22 % | Rebuild inputs and rerun the unfolding only by user decision; `build_unfold_inputs.py` takes an explicit `--db` |
| Unfold input, PROSPECT_DOWN_OVERNIGHT, file 1561 (group 300) | +0.07 %, +0.23 %, +0.06 %, −0.21 %, +0.25 % in the same bands | Same |
| Other six unfold inputs | Unchanged. NE_FACING_EAST (1078) shares group 242's v1.2.2 coefficients but is not corrected. | None |
| Down-facing scan (Figure 7, `reports/floor_scan_statistics`) | 1 of 122 points (file 1229, group 242): 50–11400 keV rate +0.011 % (0.3σ) | None |
| Cycle490C_shutdown and Cycle491_start (groups 8 and 10, 384 files) | >30 keV rate +0.05 to +0.09 % (group 10) and +0.08 to +0.86 % (group 8). 40–200 keV median +0.14 % and +2.4 % (maximum +4.2 %, reactor-off files) | Replot rate figures only by user decision. Do not mix with their uncorrected sibling groups above 1 MeV. |
| Other corrected single files (169, 207, 291, 326) | >30 keV rate +0.07 to +0.22 % | None |

**Paper-product check.** No published number changes beyond its quoted
uncertainty, and nothing in the paper was recalculated here:
- Table 8 and Table 3 bind v1.1.0, and Table 3's Russian Doll files are not in a
  corrected group.
- Figure 14 uses Russian Doll files.
- The published ancillary unfolded-flux CSVs (Figures 17–19) are unchanged.
- Figure 7 has one point at +0.011 %.
- Figures 4, 5, 6, 9 and 21 (not yet ported) and the labelled MIF spectra of
  Figures 23–27 may include corrected files (109, 1561, groups 8 and 10). Their
  plotted high-energy peaks would move by up to 14 keV in a v1.2.3 replot. A
  v1.2.3 rendering would be a new replot, not a paper-exact artifact.

Prior local databases and the public release are unchanged. Select a database
explicitly with `load_spectrum(..., db_path=...)` or `HFIRBG_CALDB`. Frozen
studies keep their bound path.
