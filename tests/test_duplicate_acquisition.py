"""One acquisition stored under two names must be counted once and stay visible under both (synthetic data)."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd

from scripts.correct_cnf_timing import digest
from scripts.export_public_data import main as export
from scripts.record_duplicate_acquisition import ALIAS, ORIGINAL, build
from src.public_data.browser import query_file_metadata
from src.public_data.catalog import build_run_catalog

SCHEMA = Path(__file__).resolve().parents[1] / 'db/HFIR_caldb.sql'


class DuplicateAcquisitionTests(unittest.TestCase):
    def test_alias_is_recorded_exposed_and_counted_once(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source, dest = root/'v1.2.4', root/'v1.2.5'
        (source/'spectra').mkdir(parents=True)
        with sqlite3.connect(source/'HFIRBG.db') as db:
            db.executescript(SCHEMA.read_text())
            db.execute("INSERT OR IGNORE INTO directory VALUES (1, 'spectra')")
            for run, (fid, name) in ((316, ORIGINAL), (317, ALIAS), (318, (5, 'other'))):
                db.execute('INSERT INTO datafile (id, name, directory_id, start_time, live_time) VALUES (?, ?, 1, 1624297622, 10)', (fid, name))
                db.execute('INSERT INTO runs (id, name) VALUES (?, ?)', (run, f'run{run}'))
                db.execute('INSERT INTO run_file_list (file_id, run_id) VALUES (?, ?)', (fid, run))
                db.execute('INSERT INTO calibration_group (id, name, A0, A1) VALUES (?, ?, 0, 1)', (run, name))
                db.execute('INSERT INTO file_calibration_group (group_id, det, file_id) VALUES (?, 1, ?)', (run, fid))
                (source/'spectra'/f'{name}.txt').write_text('1 1 3 0\n2 2 4 0\n')
        source_digest = digest(source/'HFIRBG.db')
        (source/'summary.json').write_text(json.dumps(dict(corrected_sha256=source_digest, calibration_219_173={})))

        build(source, dest)
        self.assertEqual(digest(source/'HFIRBG.db'), source_digest)
        aliases = {}
        for bundle, live in ((source, 30), (dest, 20)):  # v1.2.4 has no alias column and must still load
            self.assertEqual(build_run_catalog(bundle/'HFIRBG.db').total_live_time.sum(), live)
            files = query_file_metadata(bundle/'HFIRBG.db')
            self.assertEqual(set(files.file_id), {5, 317, 1269})
            aliases[bundle] = files.dropna(subset=['duplicate_of_file_id'])[['file_id', 'duplicate_of_file_id']].values.tolist()
        self.assertEqual(aliases, {source: [], dest: [[317, 1269]]})
        catalog = build_run_catalog(dest/'HFIRBG.db').set_index('run_id')
        self.assertEqual(catalog.duplicate_of_run_id.dropna().to_dict(), {317: 316})
        self.assertEqual(catalog.file_count.to_dict(), {316: 1, 317: 0, 318: 1})

        for args, live in (([], 20), (['--run-id', '316', '--run-id', '317'], 10), (['--run-id', '317'], 10)):
            export(['--db', str(dest/'HFIRBG.db'), 'files', '--output', str(root/'files.csv'), *args])
            files = pd.read_csv(root/'files.csv')
            self.assertEqual(files.live_time.sum(), live)
            self.assertEqual(files.set_index('file_id').duplicate_of_file_id.dropna().to_dict(), {317: 1269})

        for runs, counts, alias in (((316, 317), {1269: 7}, []), ((317,), {317: 7}, [1269])):
            out = root/'spectra.csv'
            export(['--db', str(dest/'HFIRBG.db'), '--data-root', str(dest/'spectra'), 'spectra', '--normalization', 'counts',
                    '--output', str(out), *(arg for run in runs for arg in ('--run-id', str(run)))])
            frame = pd.read_csv(out)
            self.assertEqual(frame.groupby('file_id').counts.sum().to_dict(), counts)
            self.assertEqual(frame.duplicate_of_file_id.dropna().unique().tolist(), alias)


if __name__ == '__main__':
    unittest.main()
