# Local CNF timing correction

## Acquisition dead time in local v1.2.2

Local v1.2.2 was the preferred database until v1.2.3, which copies it and
refits ten high-energy calibration groups ([HIGH_ENERGY_CALIBRATION_CORRECTION.md](HIGH_ENERGY_CALIBRATION_CORRECTION.md)).
v1.2.2 copies v1.2.1 and corrects the 1,758 matched spectra with nonzero counts whose
selected CNF live and real counters are equal. All 44 spectra with a directly
measured live-time deficit are unchanged. Counts, calibration, names, start
times and real times are unchanged. This is a new calculation, not a paper-exact
reproduction or a public release. Rebuild without reading CNF binaries:

```sh
python3 scripts/correct_cnf_dead_time.py
```

For acquisition setting 5 (40 measured files, gain product 2.04), with recorded rate
`r = counts / real_time` in Hz, the fitted non-paralyzable dead fraction is
`f = 0.000788293 + (22.0603 microseconds) r`; corrected live time is
`real_time (1-f)`. Equivalently, observed `tau = (real-live)/counts =
22.0603 microseconds + 0.000788293/r`. Leave-one-out errors in tau have
median 3.8% and maximum 17.2%. The 1-sigma live-time uncertainty combines
observed tau scatter, a 10% relative prediction allowance, and the difference
from an equally valid direct dead-fraction fit. Rates above the measured maximum
of 906 Hz are flagged as extrapolations.

Three strong Am-241 runs at maximum gain have a measured dead fraction of
5.42% with 0.04 percentage-point scatter. A same-position equal-counter run
has about 1% inferred deficit, so that fraction is not transferred to other
runs. Equal-counter maximum-gain files use the setting-5 law as a central
estimate, with 1-sigma uncertainty spanning the measured 5.42% fraction, and
are flagged `unmeasured-contested-gain`. Every other acquisition setting uses
the setting-5 rate law as a provisional
central estimate, with at least 100% relative uncertainty in the modeled dead
fraction and a setting-specific flag. The acquisition-settings ID and LTC mode
are recorded per file. No validated CNF rejected-event counter exists; the
last recorded channel is not an overflow counter. The measured max-gain test
settings have no directly comparable equal-counter partner at the same
settings, so an above-range transfer cannot be validated. All unmeasured classes
and corrections above 5% are flagged. This is an empirical acquisition model,
not a detector-response unfolding. `corrections.csv` holds per-file old/new
live time, tau, class, method, uncertainty and flags; `summary.json` holds the
model coefficients and flagged file IDs.

As an independent control, omit file `00002927` from the fit: the 12 adjacent
900-second presets `00002915`–`00002926` then average 925.80 Hz after
correction versus 924.45 Hz from `00002927` counts / measured live time,
a 0.15% difference (about one combined statistical standard deviation).

| Consumer | New rate effect from v1.2.1 | Action |
|---|---:|---|
| Paper down-facing scan | 309 corrected points: median +1.08%, range +0.15% to +2.15% | Replot if adopting v1.2.2 |
| Paper east-face scan | 17 corrected points: median +0.38%, range +0.24% to +0.59% | Replot if adopting v1.2.2 |
| Paper Russian Doll rate table and reactor-on/off inputs | Selected runs 3051–54, 4012–17: +0.09% to +0.13% | Recompute table and fit only by user decision |
| Paper unfolding inputs | Six published spectra: +0.20%, +0.25%, +0.33%, +0.34%, +1.40%, +2.20%; two restored overnights unchanged | Rebuild inputs and rerun unfolding only by user decision |
| Collimator transfer | File 186: +0.200% | Rerun comparison if adopting v1.2.2 |
| PHONON Am-241 scan | Runs 285, 286, 289: +1.75%, +1.15%, +1.65% (all unmeasured settings); measured runs 287, 288, 290 unchanged | Recalculate scan |
| Russian Doll fits | Input rate shifts about +0.09% to +0.13% for core on/off files | Refit only by user decision |

A same-position Am-241 check constrains the contested maximum-gain transfer:
file 1331 (run 286) has a 59.5-keV peak rate of 207.96 ± 0.31 Hz per
recorded real second, matching the directly measured files' peak rates per
live second. Those files give about 197–200 Hz per real second. This supports
a roughly 1% correction, not transfer of the triplet's 5.42%.

The paper figures and text, published ancillary unfolded-flux CSVs, prior local
databases and the public release remain as they were. The existing figures are
paper-exact historical artifacts; a v1.2.2 rendering would be a new replot.

## Earlier timing and name corrections

Local v1.2.1 adds the verified file-186 name correction
`CYCLE461_DOWN_FACING_OVERNIGHT` → `CYCLE491_DOWN_FACING_OVERNIGHT` and was
preferred before v1.2.2. Its start (6 May 2021) and run-295 description
agree with Cycle 491 in `reference_data/hfir_cycle_calendar.csv`. No other
`CYCLE461_*` entry exists. Timing, calibration and counts are identical to
v1.2.0. Both old versions remain untouched. `src/spectrum_names.py` is the
shared bidirectional compatibility mapping. The new spectrum directory has
one link per acquisition using the canonical name; raw/released filenames
stay unchanged. `corrections.csv` includes old/new names, `name_corrected`,
and the rename evidence alongside timing corrections.


The local `data/HFIRBG_public_data_v1.2.0/HFIRBG.db` corrects 45 live times and
108 start times identified by a survey of 1,809 Canberra CNFs (1,802 database
matches). The browser and `setup_analysis.sh` now prefer v1.2.5, then v1.2.4, v1.2.3, v1.2.2, v1.2.1, v1.2.0, and the published v1.1.0 fallback. It is not a public release; v1.1.0 is unchanged.

Select a database explicitly with the existing browser interface:

```python
from src.public_data.browser import load_spectrum
spectrum = load_spectrum(444, db_path="data/HFIRBG_public_data_v1.2.2/HFIRBG.db")
```

`HFIRBG_CALDB` also selects an explicit database; an existing `.env` that still
points at v1.1.0 is updated by rerunning `scripts/setup_analysis.sh`. Frozen
studies must continue passing their bound v1.1.0 path. Do not rerun setup
in a frozen study environment: setup upgrades the standard `.env` database
path; an explicit `db_path` binding remains authoritative. The local copy links to
the original spectra; counts, calibration assignments and run mappings are unchanged.
The added `datafile.real_time` is the selected native CNF real counter in
seconds. Equal real/live values do **not** demonstrate zero physical dead time; v1.2.2 applies the empirical correction above. The browser normalizes by selected live time.

Reproduce with the compiled reader from the private phonon-response workspace:

```sh
python3 scripts/correct_cnf_timing.py \
  --source data/HFIRBG_public_data_v1.1.0/HFIRBG.db \
  --destination data/HFIRBG_public_data_v1.2.1 \
  --reader /path/to/phonon-response/build/detresp_cnf \
  --cnf-root /path/to/HFIRBG/data
```

The destination must not exist. The generator refuses ambiguous records and
creates a new SQLite copy; it never updates the source. All bulk binary parsing
and channel summation run in C++; Python handles only small per-file metadata.
Generated `survey.csv` contains both timing records, database live time
(database real time was absent), chosen slot, rule, source digest and fractional
live/rate changes, and database and CNF start times. `corrections.csv` lists
changed live or start times and the live-time class: 19 stale-record values,
23 real-time substitutions, two placeholders (files 1078 `NE_FACING_EAST` at 0 s
and 1561 `PROSPECT_DOWN_OVERNIGHT` at 1 s) and one rule-unexplained value
(file 548). CNF start ticks are America/New_York wall time and reproduce all
1,694 intact database start times; differences above 1.5 s are replaced.
`database_status` separately records agreement with the selected live time;
the reader status describes the two CNF snapshots. `summary.json`
identifies database and survey digests, and `cnf.jsonl` retains field-level byte
evidence. These products stay in ignored storage.

Timing selection: reject missing/invalid records, then prefer later start;
with equal starts prefer longer real duration; with equal start and real,
prefer the record with live below real. Conflicting nonidentical live counters
at an otherwise tied record remain ambiguous. This is an empirically validated
acquisition rule, not vendor-certified CNF semantics. Validation includes
Am-241 peak rates and independent operator position-scan logs.

File 548 (`00002927`) is intact: the last of the 900 s preset runs
`00002918`–`00002927`, stopped at 533.68 s real, 523.13 s live. Its first record
is blank, so the text export shows an 1858 date; the database stored the preset
as live time and a negative start (2021-06-16 14:36:38 UTC in the CNF).
Negative start times made `CartScanFiles` skip 548, 1078 and 1561 as corrupted;
all three now enter the down-facing scan.

The paper's down-facing and east-face scan figures were regenerated from this
version by `HFIRBG/paper/scripts/render_position_scans.py`. The paper's rate and
RD line tables, unfolding inputs, RD reactor-on/off fits and collimator file 186
retain their live times. No frozen result or public release was modified.

`scripts/run_all_unfolds.sh` now includes `PROSPECT_DOWN_OVERNIGHT` and
`NE_FACING_EAST`. The ROOT inputs in `HFIRBG/data` carry the old live times
(1561 = 1 s, 1078 = 0 s, and 43 others), so inputs for these two were written
from this database to `data/unfold_inputs_v1.2.0`, alongside links to the six
unchanged inputs. `P2x_Analyze` must load the ROOT it was built against:
`LD_LIBRARY_PATH=/usr/local/lib/root:$P2X/lib`; a mismatched `libCore` aborts
with a double free.
