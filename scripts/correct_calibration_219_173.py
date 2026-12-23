#!/usr/bin/env python3
"""Make local v1.2.4 from v1.2.3 by replacing the linear calibration of groups 219 and 173.

The coefficients come from scripts/fit_calibration_lines.cpp; lines, residuals and limits are in
docs/HIGH_ENERGY_CALIBRATION_CORRECTION.md. The source must be v1.2.3 as its own summary.json records it."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.correct_cnf_timing import digest  # noqa: E402

LOW = 'Co60_1173;Ar41_1294;Co60_1332;K40_1461;Tl208_2615;'
# group: file, v1.2.3 (A0, A1), refitted (A0, A1), fitted lines, their residual RMS in keV before and after
GROUPS = {
    219: ((1078, 'NE_FACING_EAST'), (0.0, 0.699042), (0.171427, 0.699341689), LOW + 'Fe56_7631_DEP;Fe56_7631_SEP;Fe56_7631', 2.059, 0.144),
    173: ((831, 'TRACK_POS132_58.5'), (-0.913249, 0.700241), (0.240819, 0.699579689),
          'Eu152_1112;Eu154_1274;Eu152_1408;' + LOW + 'Fe56_7631_SEP;Fe56_7631', 2.615, 0.131)}


def build(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError('destination exists; refusing to replace a database version')
    for name in ('HFIRBG.db', 'summary.json', 'corrections.csv'):
        if (source / name).is_symlink():  # the copy would be a link too, and writing it would change the original
            raise ValueError(f'source {name} is a symlink')
    source_digest = digest(source / 'HFIRBG.db')
    summary = json.loads((source / 'summary.json').read_text())
    if 'high_energy_calibration' not in summary or summary['corrected_sha256'] != source_digest:
        raise ValueError('source is not the v1.2.3 database described by its summary.json')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.calibration-', dir=destination.parent) as tmp:
        out = Path(tmp)
        shutil.copytree(source, out, dirs_exist_ok=True, symlinks=True)
        changes = []
        with sqlite3.connect(out / 'HFIRBG.db') as db:
            for gid, (member, old, new, lines, before, after) in GROUPS.items():
                if db.execute('SELECT A0, A1 FROM calibration_group WHERE id=?', (gid,)).fetchone() != old:
                    raise ValueError(f'group {gid} does not have its v1.2.3 calibration')
                if db.execute('SELECT d.id, d.name FROM file_calibration_group f LEFT JOIN datafile d ON d.id = f.file_id '
                              'WHERE f.group_id=?', (gid,)).fetchall() != [member]:
                    raise ValueError(f'group {gid} does not hold only file {member[0]}')
                db.execute('UPDATE calibration_group SET A0=?, A1=? WHERE id=?', (*new, gid))
                changes.append(dict(file_id=member[0], file_name=member[1], calibration_group_id=gid,
                                    old_A0_keV=old[0], old_A1_keV_per_channel=old[1],
                                    new_A0_keV=new[0], new_A1_keV_per_channel=new[1],
                                    calibration_model='v1.2.4 linear refit above channel 1550 with Fe-56 escape peaks',
                                    calibration_lines=lines, calibration_residual_rms_keV=after,
                                    database_anchor_residual_rms_keV=before))
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('corrected database integrity failure')
        with (source / 'corrections.csv').open(newline='') as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        with (out / 'corrections.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows + changes)
        # Inherited v1.2.3 records list groups 219 and 173 as uncorrected; keep them only as history.
        (out / 'calibration_lines.csv').rename(out / 'calibration_lines_v1.2.3.csv')
        summary['v1.2.3_high_energy_calibration'] = summary.pop('high_energy_calibration')
        summary.update(source_database=str(source / 'HFIRBG.db'), source_sha256=source_digest,
                       corrected_sha256=digest(out / 'HFIRBG.db'),
                       calibration_219_173=dict(corrected_groups=sorted(GROUPS), corrected_files=len(changes)))
        (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        if digest(source / 'HFIRBG.db') != source_digest:
            raise ValueError('source database changed during correction')
        out.rename(destination)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/HFIRBG_public_data_v1.2.3'))
    parser.add_argument('--destination', type=Path, default=Path('data/HFIRBG_public_data_v1.2.4'))
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.destination)['calibration_219_173']))
