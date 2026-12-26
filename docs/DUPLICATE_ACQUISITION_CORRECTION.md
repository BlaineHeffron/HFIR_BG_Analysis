# Local duplicate-acquisition correction

## v1.2.5: files 317 and 1269 are one acquisition

The preferred local database is now `data/HFIRBG_public_data_v1.2.5/HFIRBG.db`. It copies
v1.2.4 and adds one column, `datafile.duplicate_of`. The column is empty except for file 317,
where it is 1269. Both files and both runs are kept, and counts, live times, names and
calibrations are unchanged. v1.2.4 is kept and stays usable: pass its path as `db_path` or in
`HFIRBG_CALDB`. This is a metadata correction, not a paper-exact reproduction or a public
release. Rebuild:

```sh
python3 scripts/record_duplicate_acquisition.py
```

| | Original | Alias |
|---|---|---|
| Run | 316, PreCycle493_HB4_hot_spot_sheets_and_bricks | 317, PreCycle493_HB4_hot_spot_sheets_and_bricks_2 |
| File | 1269, `HB4_HOT_SPOT_Pb_B&S_RXOFF` | 317, `HB4_HOT_SPOT_RXOFF` |
| Calibration group (same A0, A1) | 251 | 87 |

The file and run numbers cross over: file 317 belongs to run 317, and file 1269 to run 316.

**Evidence.**
- The two spectrum text files are byte-identical (sha256 8d7048cd…): 1,479,066 counts, start
  2021-06-21 13:47:02 local time. Both database rows have a live time of 86,394.49 s.
- The two original CNF files are byte-identical (sha256 bff822f7…).
- A scan of all 1,802 spectra in v1.2.4 found 1,801 distinct counts arrays. This is the only
  duplicate.

**Decision (Blaine Heffron, 26 December 2026).** Count the exposure once and keep both IDs, with
one marked as an alias.

## What readers see

| Where | Default |
|---|---|
| Run catalog (browser and CSV) | Run 317 has `duplicate_of_run_id` 316 and adds 0 files and 0 s. Its start and end times are kept. Totals fall from 1,802 to 1,801 files and by 86,394.49 s. |
| File catalog (browser and CSV) | Both rows are listed, and file 317 has `duplicate_of_file_id` 1269. If 1269 is listed too, the `live_time` of 317 is blank, so the column sums to the run-catalog total. If 317 is listed alone, its live time is shown. |
| Spectrum export and browser overlay | If both files are selected, only 1269 is kept, with a message. File 317 can still be loaded alone and carries `duplicate_of_file_id`. |
| Databases before v1.2.5 | The columns exist and are empty, so both files are still counted. |

The database and `load_spectrum` keep the original live time for both files. SQL queries,
`query_file_metadata` and the legacy `HFIRBG_DB` class still return both files, so code that sums
through them must leave out rows where `duplicate_of` (`duplicate_of_file_id` in
`query_file_metadata`) is set.

## Effect on existing products

**No published product was found that sums both files.** Neither name appears in the paper
configuration, the unfold inputs or the reports in this repository. No published
product was rerun; the PHONON screen values below were recomputed to measure the effect.

| Product | Uses | Effect |
|---|---|---|
| PHONON `measured/studies/insitu_eff/screen.py`, configuration-5 line screen on v1.2.2 | **Summed both.** It groups files by A0 and A1, and these two are the only files in their set. | Live time was doubled and every z was √2 too large. The highest of the 25 lines, Pb 7368 keV, falls from 2.15 to 1.52. The threshold is 5, so no selection changes. |
| PHONON `cap_he_pool` (935 files, same study) and the fits that use it | Neither file | None |
| PHONON `measured/studies/response_measured` | Counts the exposure once, as file 317 | None. It keeps the other ID, but the counts and live time are the same. |
| `scripts/rate_comparison.py` | File 317 alone, as the "HB4 Hotspot" reactor-off spectrum | No double count. See the open questions. |
| v1.2.3 and v1.2.4 calibration refits | Neither group was refitted or has a line in the v1.2.3 line table | None |

PHONON's `analysis/backgrounds/hfir_spectra.py` needs no change. It finds a file by name, and
both names still return one row each.

## Open questions

- **Was there a second reactor-off day?** Run 317 is described as the "second reactor off run in
  this configuration", but no file with different data was found. The files do not settle it: the
  acquisition ended on 22 June 2021 at 13:48:37 local time, and both CNF files were last modified
  on 23 June at 07:13:30, under 18 hours later. A modification time does not show when data were
  taken. If a separate file is found, it should replace the contents of run 317 and the alias
  should be removed.
- **Is the shielding matched in `scripts/rate_comparison.py`?** It compares file 317 with the
  reactor-on file `HB4_DOWN_OVERNIGHT_1` (run 294). Both use configuration 5 with shield
  `collimator30`. Runs 316 and 317 are described as having 2 layers of lead bricks and 3 lead
  blankets as well. Run 294 is described only as "Cycle 491 HB4 hot spot downward facing", so
  whether it had additional shielding is not established. The script was not changed.
