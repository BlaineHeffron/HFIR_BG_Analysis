#!/usr/bin/env python3
"""Make local v1.2.3 from v1.2.2 by refitting misplaced high-energy calibration groups.

Each flagged group gets a new linear (A0, A1) from its own summed raw channels, fitted only on lines above
channel CH_MIN, where the low-channel integral nonlinearity common to the whole database has ended. The 11386.5 keV
family, which diagnosed the problem, and every line below CH_MIN are holdout only."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.correct_cnf_timing import digest  # noqa: E402
from src.public_data.browser import load_spectrum, query_file_metadata  # noqa: E402
from src.public_data.peak_likelihood import peak_shape_bin_probabilities  # noqa: E402

ESC = 510.999  # annihilation-photon escape energy, keV
# (label, energy keV, partner offset keV for a jointly fitted doublet). Escapes are E - ESC and E - 2 ESC.
ANCHORS = [('Eu152_1112', 1112.08, 0), ('Co60_1173', 1173.228, 0), ('Eu154_1274', 1274.43, 0), ('Ar41_1294', 1293.64, 0),
           ('Co60_1332', 1332.492, 0), ('Eu152_1408', 1408.013, 0), ('K40_1461', 1460.82, 0),
           ('Tl208_2615', 2614.511, 0), ('Fe56_7631', 7631.18, 14.40),
           ('Al27_7724', 7724.034, 0), ('Ni58_8999_DEP', 8998.63 - 2*ESC, 0), ('Ni58_8999_SEP', 8998.63 - ESC, 0),
           ('Ni58_8999', 8998.63, 0), ('Cr53_9719_DEP', 9718.79 - 2*ESC, 0), ('Cr53_9719_SEP', 9718.79 - ESC, 0),
           ('Cr53_9719', 9718.79, 0)]
# Never used to fit: the 11386.5 keV family diagnosed the problem, and 6809.61 keV has no assigned emitter.
HOLDOUT = [('Ge75m_140', 139.68, 0), ('Ge71m_198', 198.354, 0), ('annihilation_511', 510.999, 0),
           ('Eu152_779', 778.9006, 0), ('Eu152_964', 964.082, 0), ('H1_2223', 2223.25, 0), ('T_6810', 6809.61, 0), ('Ni59_11387_DEP', 11386.5 - 2*ESC, 0),
           ('Ni59_11387_SEP', 11386.5 - ESC, 0), ('Ni59_11387', 11386.5, 0)]
FLAG_KEV, TOP_KEV, CH_MIN = 1.0, 9900.0, 1550


def fit_line(counts, a0, a1, energy, partner=0.0, shift=0.0):
    """Poisson fit of Gaussian + low-side tail (free fraction, scale 2 sigma) on a linear+step background.
    Returns the 1-based centroid channel and its error (inflated by sqrt(deviance/ndf) when above 1)."""
    centre, half = (energy + shift - a0) / a1, (8 + 0.001 * energy) / a1
    lo, hi = int(np.floor(centre - half)), int(np.ceil(centre + half + partner / a1))
    if lo < 1 or hi > counts.size - 2:
        return None
    ch = np.arange(lo, hi + 1.0)
    y = counts[lo - 1:hi].astype(float)
    if y.sum() < 50:
        return None
    offsets = [0.0] + ([partner / a1] if partner else [])
    sigma0, window = (0.98 + 1.8e-4 * energy) / a1, (3 + 0.0015 * energy) / a1

    def model(p):
        mu, s, b0, b1, step, tail = p[:6]
        m = b0 + b1 * (ch - mu) / half + step * 0.5 * erfc((ch - mu) / (np.sqrt(2) * s))
        for amp, off in zip(p[6:], offsets):
            m = m + amp * peak_shape_bin_probabilities(ch - 0.5, ch + 0.5, mu + off, s, tail, 2.0)
        return np.maximum(m, 1e-9)

    def deviance_residuals(p):
        m = model(p)
        d = 2 * (m - y + np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0))
        return np.sign(y - m) * np.sqrt(np.maximum(d, 0))

    bg = max(np.median(np.r_[y[:4], y[-4:]]), 0.5)
    net = max(y.sum() - bg * y.size, 5) / len(offsets)
    k = len(offsets)
    lower = [centre - window, 0.4 * sigma0, 0, -np.inf, -np.inf, 0] + [0] * k
    upper = [centre + window, 2.5 * sigma0, np.inf, np.inf, np.inf, 0.5] + [np.inf] * k
    best = min((least_squares(deviance_residuals, [np.clip(centre + d / a1, lower[0] + 0.1, upper[0] - 0.1),
                                                   sigma0, bg, 0, 0, 0.1] + [net] * k,
                              bounds=(lower, upper), x_scale='jac') for d in (0, -3, 3)), key=lambda r: r.cost)
    try:
        error = np.sqrt(np.abs(np.diag(np.linalg.inv(best.jac.T @ best.jac))))
    except np.linalg.LinAlgError:
        return None
    ndf = y.size - best.x.size
    error = error * np.sqrt(max(1.0, 2 * best.cost / ndf))
    if best.x[6] < 5 * error[6] or a1 * error[0] > 1.0 or 2 * best.cost > 10 * ndf:
        return None
    return best.x[0], error[0]


def measure(db):
    """Sum each calibration group whose range reaches 9.9 MeV on raw channels and fit every line."""
    meta = query_file_metadata(db)
    meta = meta[meta.calibration_A0 + meta.calibration_A1 * 16384 > TOP_KEV]
    with sqlite3.connect(f'{Path(db).resolve().as_uri()}?mode=ro', uri=True) as con:
        setting = dict(con.execute('SELECT id, acquisition_settings FROM detector_configuration'))
    groups = {}
    for row in meta.sort_values('file_id').itertuples():
        spectrum = load_spectrum(int(row.file_id), db_path=db)
        g = groups.setdefault(int(row.calibration_group_id), dict(
            a0=spectrum.calibration_A0, a1=spectrum.calibration_A1, files=[], counts=0,
            setting=setting.get(row.detector_configuration_id)))
        g['files'].append((int(row.file_id), str(row.file_name)))
        g['counts'] = g['counts'] + spectrum.counts.astype(np.int64)
    points = []
    for gid, g in groups.items():
        for kind, lines in (('anchor', ANCHORS), ('holdout', HOLDOUT)):
            for label, energy, partner in lines:
                first = fit_line(g['counts'], g['a0'], g['a1'], energy, partner)
                if first is None:
                    continue
                shift = g['a0'] + g['a1'] * first[0] - energy
                found = fit_line(g['counts'], g['a0'], g['a1'], energy, partner, shift) or first
                role = 'anchor' if kind == 'anchor' and found[0] >= CH_MIN else 'holdout'
                points.append(dict(group=gid, setting=g['setting'], line=label, role=role, energy_keV=energy,
                                   channel=found[0], channel_sigma=found[1] * g['a1'],
                                   database_residual_keV=g['a0'] + g['a1'] * found[0] - energy))
    return groups, points


def solve(points, quadratic, extra_sigma):
    """Weighted least squares E = a_g + b_g x (+ q_setting x^2), x = channel / 1e4."""
    groups = sorted({p['group'] for p in points})
    settings = sorted({p['setting'] for p in points}) if quadratic else []
    columns = 2 * len(groups) + len(settings)
    design, target, weight = np.zeros((len(points), columns)), np.zeros(len(points)), np.zeros(len(points))
    for i, p in enumerate(points):
        x, j = p['channel'] / 1e4, 2 * groups.index(p['group'])
        design[i, j:j + 2] = 1, x
        if quadratic:
            design[i, 2 * len(groups) + settings.index(p['setting'])] = x * x
        target[i], weight[i] = p['energy_keV'], 1 / np.hypot(p['channel_sigma'], extra_sigma)
    coef = np.linalg.lstsq(design * weight[:, None], target * weight, rcond=None)[0]
    quad = dict(zip(settings, coef[2 * len(groups):]))
    return {g: (coef[2 * i], coef[2 * i + 1]) for i, g in enumerate(groups)}, quad


def predict(fit, p):
    coefficients, quad = fit
    if p['group'] not in coefficients:
        return np.nan
    a, b = coefficients[p['group']]
    x = p['channel'] / 1e4
    return a + b * x + quad.get(p['setting'], 0.0) * x * x - p['energy_keV']


def rms(values):
    values = [v for v in values if np.isfinite(v)]
    return float(np.sqrt(np.mean(np.square(values)))) if values else None


def select_and_compare(points):
    """Eligibility, flagged groups, the holdout comparison of candidate models, and the chosen refit."""
    anchors = [p for p in points if p['role'] == 'anchor']
    eligible = {g for g in {p['group'] for p in anchors}
                if any(p['group'] == g and p['energy_keV'] < 3000 for p in anchors)
                and sum(p['group'] == g and p['energy_keV'] > 7000 for p in anchors) >= 2}
    points = [p for p in points if p['group'] in eligible]
    anchors = [p for p in points if p['role'] == 'anchor']
    flagged = {p['group'] for p in anchors if p['energy_keV'] > 7000 and abs(p['database_residual_keV']) > FLAG_KEV}
    # Extra per-line scatter making the linear anchor fit chi2/dof = 1.
    lo, hi = 0.0, 2.0
    for _ in range(40):
        extra = (lo + hi) / 2
        fit = solve(anchors, False, extra)
        chi2 = sum((predict(fit, p) / np.hypot(p['channel_sigma'], extra)) ** 2 for p in anchors)
        lo, hi = (extra, hi) if chi2 > len(anchors) - 2 * len(eligible) else (lo, extra)
    models = {'linear': solve(anchors, False, extra), 'linear+quadratic per setting': solve(anchors, True, extra)}
    for p in points:
        p['linear'], p['quadratic'] = predict(models['linear'], p), predict(models['linear+quadratic per setting'], p)
        p['flagged_linear'] = p['linear'] if p['group'] in flagged else p['database_residual_keV']
        p['loo_linear'] = p['loo_quadratic'] = np.nan
    for line in {p['line'] for p in anchors}:  # leave one anchor line out of every group's fit
        rest = [p for p in anchors if p['line'] != line]
        keep = {g for g in eligible if sum(p['group'] == g for p in rest) >= 2}
        rest = [p for p in rest if p['group'] in keep]
        for key, quadratic in (('loo_linear', False), ('loo_quadratic', True)):
            fit = solve(rest, quadratic, extra)
            for p in points:
                if p['line'] == line and p['role'] == 'anchor':
                    p[key] = predict(fit, p)

    def label(p):
        if p['channel'] < CH_MIN:
            return 'holdout below channel 1550'
        if p['role'] == 'anchor':
            return 'anchors 1.1-2.7 MeV' if p['energy_keV'] < 3000 else 'anchors 7.63-9.72 MeV'
        return p['line']
    comparison = {}
    for cls in sorted({label(p) for p in points}):
        sel = [p for p in points if label(p) == cls]
        row = comparison[cls] = {}
        for subset, members in (('flagged', flagged), ('unflagged', eligible - flagged)):
            part = [p for p in sel if p['group'] in members]
            row[subset] = dict(lines=len(part), before_rms_keV=rms([p['database_residual_keV'] for p in part]),
                               after_rms_keV=rms([p['flagged_linear'] for p in part]))
        # Rejected alternatives over all eligible groups: refit every group, or add a shared quadratic per
        # acquisition setting; LOO leaves one anchor line out of every group's fit.
        row['all_eligible'] = {f'{name}_rms_keV': rms([p[name] for p in sel]) for name in (
            'linear', 'quadratic', 'loo_linear', 'loo_quadratic')}
    quad = {str(k): v * 1.6384 ** 2 for k, v in models['linear+quadratic per setting'][1].items()}
    return points, eligible, flagged, models['linear'][0], extra, comparison, quad


def build(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError('destination exists; refusing to replace a database version')
    source_digest = digest(source / 'HFIRBG.db')
    groups, points = measure(source / 'HFIRBG.db')
    points, eligible, flagged, coefficients, extra, comparison, quad = select_and_compare(points)
    changes = []
    for gid in sorted(flagged):
        g, (a, b) = groups[gid], coefficients[gid]
        mine = [p for p in points if p['group'] == gid]
        fep = [p for p in mine if p['line'] == 'Ni59_11387']
        for file_id, file_name in g['files']:
            changes.append(dict(
                file_id=file_id, file_name=file_name, calibration_group_id=gid, acquisition_settings_id=g['setting'],
                old_A0_keV=g['a0'], old_A1_keV_per_channel=g['a1'], new_A0_keV=a, new_A1_keV_per_channel=b / 1e4,
                calibration_model=f'per-group linear refit above channel {CH_MIN} (weighted least squares, 1-based channels)',
                calibration_lines=';'.join(p['line'] for p in mine if p['role'] == 'anchor'),
                calibration_residual_rms_keV=rms([p['linear'] for p in mine if p['role'] == 'anchor']),
                database_anchor_residual_rms_keV=rms([p['database_residual_keV'] for p in mine
                                                      if p['role'] == 'anchor']),
                holdout_11386_database_residual_keV=fep[0]['database_residual_keV'] if fep else None,
                holdout_11386_residual_keV=fep[0]['linear'] if fep else None))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.calibration-', dir=destination.parent) as tmp:
        out = Path(tmp)
        shutil.copytree(source, out, dirs_exist_ok=True, symlinks=True)
        with sqlite3.connect(out / 'HFIRBG.db') as db:
            db.executemany('UPDATE calibration_group SET A0=?, A1=? WHERE id=?',
                           [(coefficients[g][0], coefficients[g][1] / 1e4, g) for g in sorted(flagged)])
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('corrected database integrity failure')
            # Uncorrected groups that carry a corrected group's v1.2.2 coefficients keep them.
            shared = {g: [r[0] for r in db.execute(
                'SELECT id FROM calibration_group WHERE A0=? AND A1=? ORDER BY id', (groups[g]['a0'], groups[g]['a1']))
                if r[0] not in flagged] for g in sorted(flagged)}
        with (source / 'corrections.csv').open(newline='') as stream:
            old_rows = list(csv.DictReader(stream))
        with (out / 'corrections.csv').open('w', newline='') as stream:
            fields = list(old_rows[0]) + [k for k in changes[0] if k not in old_rows[0]]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(old_rows)
            writer.writerows(changes)
        with (out / 'calibration_lines.csv').open('w', newline='') as stream:
            keys = [k for k in points[0] if k != 'channel']
            writer = csv.DictWriter(stream, fieldnames=['channel'] + keys)
            writer.writeheader()
            writer.writerows(points)
        summary = json.loads((source / 'summary.json').read_text())
        summary.update(source_database=str(source / 'HFIRBG.db'), source_sha256=source_digest,
                       corrected_sha256=digest(out / 'HFIRBG.db'), high_energy_calibration=dict(
                           model=f'per-group linear refit of flagged groups on lines above channel {CH_MIN}; '
                                 'other groups keep v1.2.2',
                           anchors=[x[0] for x in ANCHORS], holdout=[x[0] for x in HOLDOUT],
                           flag_rule=f'any database anchor residual above 7 MeV exceeds {FLAG_KEV} keV',
                           extra_line_sigma_keV=extra, eligible_groups=sorted(eligible),
                           corrected_groups=sorted(flagged), corrected_files=len(changes),
                           uncorrected_groups_sharing_v122_coefficients={str(k): v for k, v in shared.items()},
                           rejected_shared_quadratic_keV_at_channel_16384=quad, holdout_comparison=comparison))
        (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        if digest(source / 'HFIRBG.db') != source_digest:
            raise ValueError('source database changed during correction')
        out.rename(destination)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/HFIRBG_public_data_v1.2.2'))
    parser.add_argument('--destination', type=Path, default=Path('data/HFIRBG_public_data_v1.2.3'))
    args = parser.parse_args()
    result = build(args.source, args.destination)['high_energy_calibration']
    print(json.dumps({k: result[k] for k in ('corrected_groups', 'corrected_files', 'holdout_comparison')}, indent=1))
