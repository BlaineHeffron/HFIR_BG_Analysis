"""The local calibration build must change only flagged groups' coefficients and fix the 11386.5 keV holdout."""
import csv
from pathlib import Path
import sqlite3
import tempfile
import unittest

from scripts.correct_high_energy_calibration import build


class HighEnergyCalibrationTests(unittest.TestCase):
    def test_local_database_copy(self):
        source = Path(__file__).parents[1] / 'data/HFIRBG_public_data_v1.2.2'
        if not (source/'HFIRBG.db').is_file():
            self.skipTest('optional local v1.2.2 data are absent')
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'v1.2.3'
            summary = build(source, dest)['high_energy_calibration']
            corrected = set(summary['corrected_groups'])
            with sqlite3.connect(source/'HFIRBG.db') as old, sqlite3.connect(dest/'HFIRBG.db') as new:
                tables = [r[0] for r in old.execute("SELECT name FROM sqlite_master WHERE type='table'")]
                for table in tables:
                    query = f'SELECT * FROM "{table}" ORDER BY 1'
                    prior, current = old.execute(query).fetchall(), new.execute(query).fetchall()
                    if table != 'calibration_group':
                        self.assertEqual(prior, current, table)
                        continue
                    changed = {a[0] for a, b in zip(prior, current) if a != b}
                    self.assertEqual(changed, corrected)
                    self.assertTrue(all(a[:2] == b[:2] for a, b in zip(prior, current)))  # id and name kept
            with (dest/'corrections.csv').open() as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(len(reader.fieldnames), len(set(reader.fieldnames)))
                rows = [r for r in reader if r['new_A1_keV_per_channel']]
            self.assertEqual(len(rows), summary['corrected_files'])
            table8 = next(r for r in rows if r['file_id'] == '1042')
            # Group 210 read the held-out 11386.5 keV line 13.9 keV high in v1.2.2.
            self.assertGreater(float(table8['holdout_11386_database_residual_keV']), 10)
            self.assertLess(abs(float(table8['holdout_11386_residual_keV'])), 1.0)
            self.assertNotIn('Ni59_11387', table8['calibration_lines'])


if __name__ == '__main__':
    unittest.main()
