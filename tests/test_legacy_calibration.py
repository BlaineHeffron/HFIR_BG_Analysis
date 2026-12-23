"""Legacy calibration fit, its error propagation, copying to nearby groups, and rebinning (synthetic data only)."""
import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np

from src.analysis.Spectrum import PeakFit, SpectrumData, SpectrumFitter
from src.database.HFIRBG_DB import HFIRBG_DB
from src.utilities.FitUtils import linfit_to_calibration
from src.utilities.util import calibrate_nearby_runs

SCHEMA = Path(__file__).resolve().parents[1] / "db" / "HFIR_caldb.sql"
LINES = [511.0, 1173.2, 1460.8, 2614.5, 5000.0, 7724.0]
A0, A1 = 0.2, 0.7


def spectrum(name, gain=A1, lines=LINES, start=(A0, A1), seed=1):
    """Peaks at the channels of gain with counting noise, labelled with the calibration start."""
    channels = np.arange(1, 16385)
    counts = np.full(channels.size, 20.0)
    for energy in lines:
        sigma = (0.59 + 0.00015 * energy) / gain
        counts += 2000 * np.exp(-0.5 * ((channels - (energy - A0) / gain) / sigma) ** 2)
    return SpectrumData(np.random.default_rng(seed).poisson(counts).astype(np.int32), "", 100.0, *start, name)


class CalibrationFitTests(unittest.TestCase):
    def calibrate(self, offsets, errors, width):
        """Fit lines displaced by offsets [channel] with centroid errors [channel] and peak width [keV]."""
        fitter = SpectrumFitter(LINES)
        fitter.A0, fitter.A1 = 0.5, 0.7003
        for energy, offset, error in zip(LINES, offsets, errors):
            parameters = [1000.0, 0.0, 0.5 + 0.7003 * ((energy - A0) / A1 + offset), width, width, 0.0, 0.0, 0.0]
            fitter.fit_values[energy] = PeakFit(parameters, [1.0, 0, 0.7003 * error, 0, 0, 0, 0, 0], None, None, None)
        return fitter.retrieve_calibration()[0]

    def test_poorly_measured_line_does_not_move_the_fit(self):
        cal = self.calibrate([0, 0, 0, 0, 0, 5.0], [0.01] * 5 + [20.0], 2.0)
        self.assertAlmostEqual(cal[0] + cal[1] * 11000, A0 + A1 * 11000, delta=0.05)

    def test_misfit_is_judged_by_centroid_error_in_channels(self):
        for size, accepted in ((0.008, True), (0.012, False), (0.1, False)):
            with self.subTest(size=size):
                cal = self.calibrate([size, -size] * 3, [0.01] * 6, 5.0)
                self.assertEqual(cal is not None, accepted)

    def test_lines_without_a_positive_finite_centroid_error_are_not_used(self):
        for bad in (0.0, np.inf, np.nan):
            with self.subTest(error=bad):
                cal = self.calibrate([0, 0, 0, 0, 0, 50.0], [0.01] * 5 + [bad], 2.0)
                self.assertAlmostEqual(cal[1], A1, places=6)

    def test_error_propagation(self):
        cov = np.array([[4e-10, -9e-7], [-9e-7, 1e-2]])
        for intercept in (-0.3, 0.0, 250.0):
            coeff = np.array([1.43, intercept])
            jac = np.array([(np.array(linfit_to_calibration(coeff + d, cov)[0])
                             - linfit_to_calibration(coeff - d, cov)[0]) / 2e-6 for d in 1e-6 * np.eye(2)]).T
            np.testing.assert_allclose(linfit_to_calibration(coeff, cov)[1],
                                       np.sqrt(np.diag(jac @ cov @ jac.T)), rtol=1e-5)


class NearbyGroupTests(unittest.TestCase):
    def test_only_groups_whose_own_lines_agree_are_updated(self):
        old = (0.5, 0.7003)
        spectra = {"source": spectrum("source", start=old), "agrees": spectrum("agrees", start=old, seed=2),
                   "disagrees": spectrum("disagrees", gain=0.7007, start=old),
                   "no_lines": spectrum("no_lines", lines=[], start=old),
                   "two_lines": spectrum("two_lines", lines=LINES[:2], start=old), "unreadable": None,
                   "no_path": None}

        def load(path, _):
            if spectra[Path(path).stem] is None:
                raise OSError("unreadable")
            return spectra[Path(path).stem]

        db = HFIRBG_DB(":memory:")
        self.addCleanup(db.close)
        db.cur.executescript(SCHEMA.read_text())
        db.insert_or_ignore("detector", ["type", "description"], ["HPGe", ""])
        db.insert_or_ignore("detector_configuration", ["detector", "detector_settings", "acquisition_settings"], [1, 1, 1])
        db.insert_or_ignore("directory", ["id", "path"], [1, "."])
        for i, name in enumerate(spectra, start=1):
            db.insert_or_ignore("datafile", ["id", "name", "directory_id", "start_time"], [i, name, 2 if name == "no_path" else 1, 1000 + i])
            db.insert_or_ignore("runs", ["id", "name", "detector_configuration"], [i, name, 1])
            db.insert_file_list(i, [i])
            db.insert_calibration(*old, name)
        with patch("src.utilities.util.retrieve_data", side_effect=load), contextlib.redirect_stdout(io.StringIO()) as out:
            updated = calibrate_nearby_runs({"source": spectra["source"]}, LINES, db, dt=100)
        db.cur.connection.rollback()  # only committed updates survive
        cal = {name: db.retrieve_calibration(name) for name in spectra}
        self.assertAlmostEqual(cal["source"][1], A1, places=4)
        self.assertEqual(cal["agrees"], cal["source"])
        self.assertEqual({cal[name] for name in ("disagrees", "no_lines", "two_lines", "unreadable", "no_path")}, {old})
        self.assertEqual(updated, {2})
        self.assertEqual(out.getvalue().count("keeps its coefficients"), 5)


class RebinTests(unittest.TestCase):
    def test_bins_narrower_than_a_channel_keep_every_count(self):
        spec = SpectrumData(np.array([0, 100, 0]), "", 1.0, 0.0, 1.0, "rebin")
        for edges, expected in (([1.5, 1.7, 1.9, 2.6], [0, 20, 20, 60, 0]), ([1.6, 1.7, 1.9, 2.2], [10, 10, 20, 30, 30]),
                                ([1.5, 1.75, 2.0, 2.5], [0, 25, 25, 50, 0])):
            with self.subTest(edges=edges):
                spec.rebin(np.array(edges))
                np.testing.assert_allclose(spec.hist, expected, rtol=1e-5)

    def test_rebin_factor_keeps_the_overflow(self):
        spec = SpectrumData(np.array([1, 2, 3, 4, 5, 6]), "", 1.0, 0.0, 1.0, "rebin")
        spec.rebin(np.array([1.5, 2.5, 3.5, 4.5, 5.5]))
        spec.rebin_factor(2)
        np.testing.assert_allclose(spec.hist, [1, 5, 9, 6])


if __name__ == "__main__":
    unittest.main()
