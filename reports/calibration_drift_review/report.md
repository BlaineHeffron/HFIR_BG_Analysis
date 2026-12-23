# HFIR HPGe calibration review and run-to-run gain drift

Review of 23 December 2026, at commit 7b54112. File and line references are to that commit. It covers the 935 high-range configuration-5 files. This is a diagnostic, not a paper-exact reproduction.

## Result

- **Run-to-run gain drift is negligible.** In the reactor-on groups the block gains vary by 1.7–2.8 × 10⁻⁵ rms and by at most 5 × 10⁻⁵ (3 h blocks), which is about 0.4 keV at 7631 keV. One linear calibration per group is adequate, and no gain correction is needed.
- **The calibration code has defects** in weighting, error propagation, copying between groups and rebinning (section 2).
- **Two groups need their calibration checked:** 219 and 173.

## 1. Drift measurement

**Data.** All 935 configuration-5 files, with their database v1.2.3 calibration.
The A0 and A1 used match the database for every file (database sha256 a71cdbdc…). PR #1 changed 391 of them.

**Method** (C++ and Minuit2). The peak shape comes from each group's sum: a Gaussian, a low-side tail, a step and a linear background. Each file, and each block of about 3 h, is then fitted with that shape held fixed; only area, position and background are free.

**Cuts.**
- Groups: more than one file, or at least 2 h live. Shorter single-file groups are skipped, because one file cannot show drift between runs.
- Lines in the group sum: area at least 10 × its error, and position error at most 0.6 keV.
- Lines in a file or block: a valid fit, area at least 5 × its error, position error at most 0.25σ + 0.5 keV, and position not at the fit limit (0.0014 E + 1.9 keV).

**Spread at 7631 keV per file, and common gain per 3 h block:**

| Group | Files (accepted at 7631) | Span | 7631 per file, noise-subtracted | Block gain rms, observed | Block gain rms, noise-subtracted | Block range |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 133 (133) | 2.8 d | 0.24 keV, 3.1 × 10⁻⁵ | 2.8 × 10⁻⁵ | 2.9 × 10⁻⁵ | −5.0 to +4.3 × 10⁻⁵ |
| 10 | 192 (190) | 2.0 d | 0.14 keV, 1.9 × 10⁻⁵ | 1.9 × 10⁻⁵ | 2.0 × 10⁻⁵ | −3.4 to +3.3 × 10⁻⁵ |
| 8, active part | 53 (52) | 0.5 d | 0.22 keV, 2.9 × 10⁻⁵ | 2.2 × 10⁻⁵ | 2.4 × 10⁻⁵ | −3.9 to +1.9 × 10⁻⁵ |
| 7 | 69 (10) | 0.7 d | 0.42 keV, 5.5 × 10⁻⁵ | 1.7 × 10⁻⁵ | 1.8 × 10⁻⁵ | −1.2 to +3.5 × 10⁻⁵ |
| 16, reactor off | 83 (0) | 0.9 d | no line | 2.8 × 10⁻⁵ | 1.8 × 10⁻⁵, consistent with zero | −4.2 to +3.8 × 10⁻⁵ |
| 1, reactor off | 33 (0) | 10.7 d | no line | 6.4 × 10⁻⁵ | 6.3 × 10⁻⁵ | −1.1 to +1.1 × 10⁻⁴ |

- **Noise-subtracted, per file:** √[(χ² − ndf)/Σw × n/ndf], with w = 1/error² and χ² taken about the weighted mean. For blocks: the sample variance of the gains minus their mean squared error. The noise-subtracted value can exceed the observed one because it uses n − 1.
- **Group 8, active part:** files 0–52 in time order and 3 h blocks 0–4. Without that selection the 7631 keV value is 0.47 keV from 53 fits; the extra fit is file 541, after shutdown, with no real line. Block 4 runs past the shutdown.

The per-file position error at 7631 keV is 0.09 keV in group 4 and 0.35 keV in group 10.

**By line, 3 h blocks (noise-subtracted rms, keV; group 8 is blocks 0–4 only):**

| Line (keV) | Group 1 | Group 4 | Group 7 | Group 8 | Group 10 | Group 16 |
|---|---:|---:|---:|---:|---:|---:|
| 1460.8 | 0.09 | 0 | 0 | 0.08 | 0.07 | 0.03 |
| 2614.5 | 0.17 | – | – | – | – | 0.13 |
| 7631/7646 | – | 0.23 | 0.14 | 0.12 | 0.13 | – |
| 7724 | – | – | 0.19 | 0.15 | 0.14 | – |
| 9297.68 | – | 0.30 | – | 0.38 | 0.17 | – |
| 11386.5 | – | – | 0.06 | 0.40 | 0.27 | – |

"–" means the line is too weak or failed the fit cuts.

- **It looks like a gain change.** The spread grows with energy. With offset and gain both free, the block offsets in groups 4, 7, 8 (blocks 0–4) and 10 stay within 0.014 keV.
- **Group 166** (Cycle491_10pwr) is two files of 6 minutes each. Only the 511 keV line can be fitted, and the two files agree there (0.06 ± 0.12 keV). Its high-energy drift cannot be measured, because it has too few counts.
- **Every other group is a single file**, so it has no drift between runs.

## 2. How the calibration works

- **Form.** Linear, E = A0 + A1 × channel (channels from 1). The database has no other term, no errors, no line list and no validity range (`db/HFIR_caldb.sql:43-48`).
- **Fit.** `SpectrumFitter.retrieve_calibration` fits peak centroids and a line through them (`src/analysis/Spectrum.py:1044`, `src/utilities/FitUtils.py:8`).
- **Which way the fit runs.** It fits channel against energy and then inverts: A1 = 1/slope, A0 = −intercept/slope (`FitUtils.py:42-48`).
- **Assignment.** One (A0, A1) per calibration group.
  - `set_calibration_groups` first fills the groups from the A0 and A1 in each text file's header, without replacing existing values (`src/database/HFIRBG_DB.py:113-125`, `src/utilities/util.py:668-681`).
  - A file with no group joins the one named after its run, so files in a run share a calibration. A file with no run gets a group named after the file (`HFIRBG_DB.py:360-371`).
  - When reading, the legacy loader uses the database values if there are any, otherwise the header's (`util.py:123-141`).
- **PR #1 (v1.2.3).** Refits ten groups (392 files), each from its own sum.
  - Anchors are 16 lines or escape peaks from 1.11 to 9.72 MeV, used only at or above channel 1,550 (`scripts/correct_high_energy_calibration.py:27-37,108`).
  - A group needs one anchor below 3 MeV and two above 7 MeV, and is refitted if any anchor above 7 MeV is more than 1 keV off (`:149-154`).
  - It assumes no drift inside a group. This review supports that to about 3 × 10⁻⁵.
- **Range.** In the PR #1 groups, energies above 9.72 MeV are extrapolated. The legacy line list includes 11386.5 keV (`scripts/calibrate_spectra.py:17`), but the database does not say which lines each group used. In groups 7, 8, 10, 43, 91 and 326 the 11386.5 keV line reads 0.4–1.5 keV high. Below channel 1,550 the known nonlinearity remains.
- **Browser.** `load_spectrum` computes E = A0 + A1 × channel with a constant bin width A1 (`src/public_data/browser.py:304-316`). Counts are divided by live time, or by live time × bin width, only on export (`:444-476`).
- **Summing.** Raw channels and live times are added; nothing aligns gains. `SpectrumData.add` requires equal A0 and A1 (`Spectrum.py:76-84`). `accumulate_spectra_exact` also requires the same run and group (`browser.py:332-414`). Both are adequate for the drift measured here.

### Weaknesses

| # | Where | Problem | Effect |
|---:|---|---|---|
| 1 | `Spectrum.py:1074,1083` | The line fit is weighted by peak **width** in keV, not by centroid error in channels. | Strong and weak lines count almost the same. The acceptance test (`:1111,1117`; `FitUtils.py:38-39`) is the mean channel misfit divided by the width in keV, below 1. It mixes units and ignores the centroid errors. |
| 2 | `util.py:1026-1036` | One fit is copied to every group within ±2 days on the same detector configuration (`calibrate_spectra.py:23,38`), except groups being fitted directly. The receiving group's own lines are not checked. | One of several causes of the errors PR #1 fixed; the others are the low-channel nonlinearity and fits to low lines (`docs/HIGH_ENERGY_CALIBRATION_CORRECTION.md:96-111`). |
| 3 | `calibrate_rd.py:13` | Highest line is 2614.5 keV. | Used at high range, this extrapolates by a factor of four. |
| 4 | `HFIRBG_DB.py:305-317,344-358` | Refitting one file overwrites the whole group. A change above 1 % only prints a warning. | One bad fit moves every file in the run, with no record. |
| 5 | `db/HFIR_caldb.sql:43-48` | No errors, lines, range or source stored. | A copied or extrapolated calibration cannot be recognised. |
| 6 | `FitUtils.py:46-47` | The A1 error uses the intercept's error instead of the slope's, and the covariance term in the A0 error has the wrong sign. | Printed errors are wrong. They are not stored, so no data product changes. |
| 7 | `Spectrum.py:1090-1098` | With `allow_undetermined`, one line sets A0 = 0 and two lines give an exact fit, both with zero error. | No sign that the calibration is weak. |
| 8 | `Spectrum.py:289` | Rebinning to bins narrower than a channel uses the wrong part of the last bin, so counts can be lost or added. A test with 100 counts returned 50. | Only for sub-channel bins. `:107` also drops the overflow in `rebin_factor`. |
| 9 | `HFIRBG_DB.py:353,369,373-377` | Detector 1 is hard-coded on writing, and the lookup ignores the detector. | Wrong only if a file has two detectors. |

### Groups to check in v1.2.3

PR #1 kept copied coefficients for groups 219, 173, 1 and 215 because it judged they had too few lines to refit. These are the residuals I measure:

| Group | Run | Measured residual (keV) | Status |
|---:|---|---|---|
| 219 | Cycle492_NE_East (file 1078, an unfold input) | −0.71 ± 0.02 at 1461; −1.2 ± 0.3 at 2615; −3.5 ± 0.4 at 7631 | Candidate for validation; one high-energy line |
| 173 | TRACK_POS132_58.5 | +1.3 ± 0.1 at 2615; +5.3 ± 0.2 at 7120 | Candidate for validation; one escape peak, 271 counts |
| 1 | PostCycle490C_MIF_8hour_sequence | +0.91 ± 0.07 at 2615 | No usable high-energy line |
| 215 | PostCycle490C_nominal | +1.1 ± 0.3 at 2615 | No usable high-energy line |

Group 207 (TRACK_POS55_48) was refitted by PR #1. Its 11386.5 keV line reads −1.3 ± 0.4 keV, from 176 counts, so it is only worth watching.

## 3. Proposals

Proposal B is implemented in the pull request that adds this report. The others are not.

| Option | Rerun downstream | Advice |
|---|---|---|
| Gain correction per run or per 3 h | Every summed spectrum and every fit on it | **No.** The 7631 keV width in group 4 would shrink by an estimated 0.4 %. |
| Quadratic or higher term | All calibrated products | **No.** PR #1 found that a shared quadratic made 11.4 MeV worse. |
| **A.** Validate groups 219 and 173 on their own lines, then refit if confirmed | If refitted: unfold input NE_FACING_EAST and its unfolding (219); TRACK_POS132 plots (173) | **Validate first**, then "Calibration: refit groups 219 and 173" |
| **B.** Fix items 1, 6 and 8, and stop item 2 copying unchecked | Nothing, until someone recalibrates | **Yes**, "Calibration: weight line fits by centroid error" |
| **C.** Store lines, range and errors with each calibration | Nothing | Optional; needs a schema change |

## Checks

- No database, source spectrum or stored coefficient was changed.
- Two group 8 fits recorded after shutdown (files 541 and 644, about 130 counts above 3 MeV) passed the cuts with no real line. They are not in the group 8 numbers above.
- Fit errors have a counting-statistics floor, because Minuit returned near-zero errors on empty peaks.