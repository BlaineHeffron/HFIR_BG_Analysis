"""The v1.2.4 build must change only groups 219 and 173, and only from their v1.2.3 calibration (synthetic data)."""
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from scripts.correct_calibration_219_173 import GROUPS, build
from scripts.correct_cnf_timing import digest

SCHEMA = Path(__file__).resolve().parents[1] / 'db/HFIR_caldb.sql'
FIELDS = ('file_id file_name calibration_group_id old_A0_keV old_A1_keV_per_channel new_A0_keV new_A1_keV_per_channel '
          'calibration_model calibration_lines calibration_residual_rms_keV database_anchor_residual_rms_keV').split()


def calibrations(bundle):
    with sqlite3.connect(bundle/'HFIRBG.db') as db:
        return {r[0]: r[1:] for r in db.execute('SELECT id, A0, A1 FROM calibration_group')}


class RefitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source, self.dest = Path(tmp.name)/'v1.2.3', Path(tmp.name)/'v1.2.4'
        self.source.mkdir()
        with sqlite3.connect(self.source/'HFIRBG.db') as db:
            db.executescript(SCHEMA.read_text())
            for gid, (member, cal, *_) in {**GROUPS, 215: ((1063, 'other'), (-0.789, 0.70005))}.items():
                db.execute('INSERT INTO calibration_group (id, name, A0, A1) VALUES (?, ?, ?, ?)', (gid, f'g{gid}', *cal))
                db.execute('INSERT INTO datafile (id, name, directory_id) VALUES (?, ?, 1)', member)
                db.execute('INSERT INTO file_calibration_group (group_id, det, file_id) VALUES (?, 1, ?)', (gid, member[0]))
        (self.source/'corrections.csv').write_text(','.join(FIELDS) + '\n7,earlier' + ',' * (len(FIELDS) - 2) + '\n')
        (self.source/'calibration_lines.csv').write_text('v1.2.3 lines')
        self.sign()

    def sign(self, **history):
        """Record the database digest, as the v1.2.3 build does."""
        history = history or dict(high_energy_calibration={'corrected_groups': [8]})
        (self.source/'summary.json').write_text(json.dumps(dict(corrected_sha256=digest(self.source/'HFIRBG.db'), **history)))

    def sql(self, statement):
        with sqlite3.connect(self.source/'HFIRBG.db') as db:
            db.execute(statement)

    def link(self, name):
        original = self.source.parent/name
        (self.source/name).rename(original)
        (self.source/name).symlink_to(original)

    def test_only_the_two_groups_change(self):
        before = calibrations(self.source)
        build(self.source, self.dest)
        self.assertEqual(calibrations(self.source), before)
        self.assertEqual(calibrations(self.dest), before | {gid: g[2] for gid, g in GROUPS.items()})
        with (self.dest/'corrections.csv').open() as stream:
            self.assertEqual([r['file_id'] for r in csv.DictReader(stream)], ['7', '1078', '831'])
        summary = json.loads((self.dest/'summary.json').read_text())
        self.assertNotIn('high_energy_calibration', summary)  # it lists 219 and 173 as uncorrected
        self.assertEqual(summary['v1.2.3_high_energy_calibration'], {'corrected_groups': [8]})
        self.assertEqual(summary['corrected_sha256'], digest(self.dest/'HFIRBG.db'))
        self.assertFalse((self.dest/'calibration_lines.csv').exists())
        self.assertEqual((self.dest/'calibration_lines_v1.2.3.csv').read_text(), 'v1.2.3 lines')
        with self.assertRaisesRegex(ValueError, 'refusing to replace'):
            build(self.source, self.dest)

    def test_any_other_source_is_refused_and_left_unchanged(self):
        cases = {
            'v1.2.2 metadata': (lambda: self.sign(dead_time_model={}), 'not the v1.2.3'),
            'database differs from its digest': (lambda: self.sql('UPDATE datafile SET live_time=1'), 'not the v1.2.3'),
            'other coefficients': (lambda: (self.sql('UPDATE calibration_group SET A1=0.7 WHERE id=173'), self.sign()), 'group 173'),
            'another file in the group': (lambda: (self.sql('UPDATE file_calibration_group SET group_id=219 WHERE file_id=1063'),
                                                   self.sign()), 'group 219'),
            'the wrong file': (lambda: (self.sql("UPDATE datafile SET name='else' WHERE id=831"), self.sign()), 'group 173'),
            **{f'linked {name}': (lambda name=name: self.link(name), f'{name} is a symlink')
               for name in ('HFIRBG.db', 'summary.json', 'corrections.csv')}}
        for case, (change, message) in cases.items():
            with self.subTest(case):
                self.setUp()
                change()
                before = {p.name: p.read_bytes() for p in self.source.iterdir()}
                with self.assertRaisesRegex(ValueError, message):
                    build(self.source, self.dest)
                self.assertFalse(self.dest.exists())
                self.assertEqual({p.name: p.read_bytes() for p in self.source.iterdir()}, before)


if __name__ == '__main__':
    unittest.main()
