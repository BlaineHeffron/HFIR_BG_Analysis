#!/usr/bin/env python3
"""Make local v1.2.5 from v1.2.4 by recording that file 317 is the same acquisition as file 1269.

Adds datafile.duplicate_of, NULL except for file 317. Evidence and limits are in
docs/DUPLICATE_ACQUISITION_CORRECTION.md. The source must be v1.2.4 as its own summary.json records it."""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.correct_cnf_timing import digest  # noqa: E402

ORIGINAL = (1269, 'HB4_HOT_SPOT_Pb_B&S_RXOFF')  # run 316
ALIAS = (317, 'HB4_HOT_SPOT_RXOFF')  # run 317


def build(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError('destination exists; refusing to replace a database version')
    for name in ('HFIRBG.db', 'summary.json'):
        if (source / name).is_symlink():  # the copy would be a link too, and writing it would change the original
            raise ValueError(f'source {name} is a symlink')
    source_digest = digest(source / 'HFIRBG.db')
    summary = json.loads((source / 'summary.json').read_text())
    if ('calibration_219_173' not in summary or 'duplicate_of' in summary
            or summary['corrected_sha256'] != source_digest):
        raise ValueError('source is not the v1.2.4 database described by its summary.json')
    if len({digest(source / 'spectra' / f'{name}.txt') for _, name in (ORIGINAL, ALIAS)}) != 1:
        raise ValueError('the two spectrum files differ')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.duplicate-', dir=destination.parent) as tmp:
        out = Path(tmp)
        shutil.copytree(source, out, dirs_exist_ok=True, symlinks=True)
        with sqlite3.connect(out / 'HFIRBG.db') as db:
            rows = [db.execute('SELECT name, start_time, live_time FROM datafile WHERE id=?', (fid,)).fetchone()
                    for fid, _ in (ORIGINAL, ALIAS)]
            if None in rows or [r[0] for r in rows] != [ORIGINAL[1], ALIAS[1]] or rows[0][1:] != rows[1][1:]:
                raise ValueError('the two database rows do not describe one acquisition')
            db.execute('ALTER TABLE datafile ADD COLUMN duplicate_of INTEGER REFERENCES datafile(id)')
            db.execute('UPDATE datafile SET duplicate_of=? WHERE id=?', (ORIGINAL[0], ALIAS[0]))
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('new database integrity failure')
        summary.update(source_database=str(source / 'HFIRBG.db'), source_sha256=source_digest,
                       corrected_sha256=digest(out / 'HFIRBG.db'), duplicate_of={str(ALIAS[0]): ORIGINAL[0]})
        (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        if digest(source / 'HFIRBG.db') != source_digest:
            raise ValueError('source database changed during the build')
        out.rename(destination)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/HFIRBG_public_data_v1.2.4'))
    parser.add_argument('--destination', type=Path, default=Path('data/HFIRBG_public_data_v1.2.5'))
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.destination)['duplicate_of']))
