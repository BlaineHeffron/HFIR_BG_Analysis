// Fit one spectrum's calibration lines and refit its linear energy scale. Writes only to stdout.
// Same peak model, cuts, channel-1,550 limit and 0.13 keV line scatter as correct_high_energy_calibration.py, fitted
// with Minuit2; the Fe-56 7631 keV escape peaks are added as anchors.
// Build: g++ -O2 -std=c++17 -o fit_calibration_lines scripts/fit_calibration_lines.cpp $(root-config --cflags --libs) -lMinuit2
// Use:   ./fit_calibration_lines SPECTRUM.txt A0 A1      (A0, A1: the calibration to test; also the starting point)
#include "Minuit2/FCNBase.h"
#include "Minuit2/FunctionMinimum.h"
#include "Minuit2/MnHesse.h"
#include "Minuit2/MnMigrad.h"
#include "Minuit2/MnUserParameters.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
using std::vector;
constexpr double ESC = 510.999, SCATTER = 0.13, CH_MIN = 1550;
struct Line { const char* name; double e, partner; bool anchor; };  // partner: offset of a jointly fitted second peak
const vector<Line> LINES = {
    {"annihilation_511", 510.999, 0, false}, {"Eu152_779", 778.9006, 0, false}, {"Eu152_964", 964.082, 0, false},
    {"Eu152_1112", 1112.08, 0, true}, {"Co60_1173", 1173.228, 0, true}, {"Eu154_1274", 1274.43, 0, true},
    {"Ar41_1294", 1293.64, 0, true}, {"Co60_1332", 1332.492, 0, true}, {"Eu152_1408", 1408.013, 0, true},
    {"K40_1461", 1460.82, 0, true}, {"H1_2223", 2223.25, 0, false}, {"Tl208_2615", 2614.511, 0, true},
    {"Fe56_7631_DEP", 7631.18 - 2 * ESC, 14.40, true}, {"T_6810", 6809.61, 0, false},
    {"Fe56_7631_SEP", 7631.18 - ESC, 14.40, true}, {"Fe56_7631", 7631.18, 14.40, true},
    {"Al27_7724", 7724.034, 0, true}, {"Ni58_8999_DEP", 8998.63 - 2 * ESC, 0, true},
    {"Ni58_8999_SEP", 8998.63 - ESC, 0, true}, {"Ni58_8999", 8998.63, 0, true},
    {"Cr53_9719_DEP", 9718.79 - 2 * ESC, 0, true}, {"Cr53_9719_SEP", 9718.79 - ESC, 0, true},
    {"Cr53_9719", 9718.79, 0, true}, {"Ni59_11387_DEP", 11386.5 - 2 * ESC, 0, false},
    {"Ni59_11387_SEP", 11386.5 - ESC, 0, false}, {"Ni59_11387", 11386.5, 0, false}};

double phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
// CDF of a Gaussian with a fraction f convolved with a low-side exponential of scale 2 s.
double cdf(double d, double s, double f) { return phi(d / s) + f * std::exp(d / (2 * s) + 0.125) * phi(-d / s - 0.5); }

struct Deviance : ROOT::Minuit2::FCNBase {  // Poisson; p = centroid, sigma, b0, b1, step, tail, area, partner area
    vector<double> ch, y;
    double offset = 0, half = 1;
    double operator()(const vector<double>& p) const override {
        double total = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            const double x = ch[i] - p[0];
            double m = p[2] + p[3] * x / half + p[4] * 0.5 * std::erfc(x / (std::sqrt(2.0) * p[1])) +
                       p[6] * (cdf(x + 0.5, p[1], p[5]) - cdf(x - 0.5, p[1], p[5]));
            if (offset > 0) m += p[7] * (cdf(x - offset + 0.5, p[1], p[5]) - cdf(x - offset - 0.5, p[1], p[5]));
            m = std::max(m, 1e-9);
            total += 2 * (m - y[i] + (y[i] > 0 ? y[i] * std::log(y[i] / m) : 0));
        }
        return total;
    }
    double Up() const override { return 1; }
};
struct Fit { bool ok = false; double ch = 0, sd = 0, area = 0, areaSd = 0; };

Fit fitLine(const vector<double>& counts, double a0, double a1, const Line& line, double shift) {
    Fit r;
    const double centre = (line.e + shift - a0) / a1;
    Deviance f;
    f.half = (8 + 0.001 * line.e) / a1;
    f.offset = line.partner / a1;
    const int lo = int(std::floor(centre - f.half)), hi = int(std::ceil(centre + f.half + f.offset));
    if (lo < 1 || hi > int(counts.size()) - 2) return r;
    double total = 0;
    for (int k = lo; k <= hi; ++k) { f.ch.push_back(k); f.y.push_back(counts[k - 1]); total += counts[k - 1]; }
    if (total < 50) return r;
    vector<double> edge(f.y.begin(), f.y.begin() + 4);
    edge.insert(edge.end(), f.y.end() - 4, f.y.end());
    std::sort(edge.begin(), edge.end());
    const double bg = std::max(0.5 * (edge[3] + edge[4]), 0.5), net = std::max(total - bg * f.y.size(), 5.0) / (line.partner > 0 ? 2 : 1);
    const double s0 = (0.98 + 1.8e-4 * line.e) / a1, window = (3 + 0.0015 * line.e) / a1, db = 0.1 * bg + 0.1, da = 0.1 * net + 1;
    double best = 1e300;
    for (double d : {0.0, -3.0, 3.0}) {
        ROOT::Minuit2::MnUserParameters p;
        p.Add("centroid", std::min(std::max(centre + d / a1, centre - window + 0.1), centre + window - 0.1), 0.3, centre - window, centre + window);
        p.Add("sigma", s0, 0.1 * s0, 0.4 * s0, 2.5 * s0);
        p.Add("b0", bg, db); p.SetLowerLimit("b0", 0);
        p.Add("b1", 0, db);
        p.Add("step", 0, db);
        p.Add("tail", 0.1, 0.05, 0, 0.5);
        p.Add("area", net, da); p.SetLowerLimit("area", 0);
        p.Add("partner", line.partner > 0 ? net : 0, da); p.SetLowerLimit("partner", 0);
        if (line.partner <= 0) p.Fix("partner");
        auto min = ROOT::Minuit2::MnMigrad(f, p)(20000);
        if (min.Fval() >= best) continue;
        best = min.Fval();
        ROOT::Minuit2::MnHesse()(f, min);
        const auto& u = min.UserState();
        const double reduced = best / (int(f.y.size()) - int(u.VariableParameters())), inflate = std::sqrt(std::max(1.0, reduced));
        // Counting-statistics floor: HESSE can return near-zero errors at a limit.
        const double signal = u.Value(6) + (line.partner > 0 ? u.Value(7) : 0), noise = std::sqrt(signal + 4 * u.Value(1) * std::max(u.Value(2), 0.0)) / std::max(signal, 1.0);
        r = {false, u.Value(0), std::max(u.Error(0), u.Value(1) * noise) * inflate, u.Value(6), std::max(u.Error(6), u.Value(6) * noise) * inflate};
        r.ok = min.IsValid() && u.HasCovariance() && r.area >= 5 * r.areaSd && a1 * r.sd <= 1 && reduced <= 10;
    }
    return r;
}

struct Point { const Line* line; Fit fit; };
struct Scale { double a = NAN, b = NAN, chi2 = 0; int n = 0; };
Scale solve(const vector<Point>& points, double a1, const Line* skip) {
    double s = 0, x = 0, y = 0, xx = 0, xy = 0;
    Scale r;
    auto used = [&](const Point& p) { return p.line->anchor && p.fit.ch >= CH_MIN && p.line != skip; };
    auto weight = [&](const Point& p) { return 1 / (std::pow(a1 * p.fit.sd, 2) + SCATTER * SCATTER); };
    for (const auto& p : points) {
        if (!used(p)) continue;
        const double w = weight(p), c = p.fit.ch, e = p.line->e;
        s += w; x += w * c; y += w * e; xx += w * c * c; xy += w * c * e; ++r.n;
    }
    if (r.n < 2) return r;
    r.b = (s * xy - x * y) / (s * xx - x * x);
    r.a = (y - r.b * x) / s;
    for (const auto& p : points) if (used(p)) r.chi2 += weight(p) * std::pow(r.a + r.b * p.fit.ch - p.line->e, 2);
    return r;
}

int main(int argc, char** argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: fit_calibration_lines SPECTRUM.txt A0 A1\n"); return 2; }
    const double a0 = std::atof(argv[2]), a1 = std::atof(argv[3]);
    std::ifstream in(argv[1]);
    vector<double> counts;
    for (std::string row; std::getline(in, row);) {
        if (row.empty() || row[0] == '#') continue;
        std::istringstream columns(row);
        double channel, energy, n;
        if (!(columns >> channel >> energy >> n) || channel != double(counts.size() + 1)) { std::fprintf(stderr, "bad row: %s\n", row.c_str()); return 1; }
        counts.push_back(n);
    }
    if (counts.empty() || !(a1 > 0)) { std::fprintf(stderr, "no counts, or A1 is not positive\n"); return 1; }
    vector<Point> points;
    for (const auto& line : LINES) {
        const Fit first = fitLine(counts, a0, a1, line, 0);
        if (!first.ok) continue;
        const Fit second = fitLine(counts, a0, a1, line, a0 + a1 * first.ch - line.e);
        points.push_back({&line, second.ok ? second : first});
    }
    const Scale all = solve(points, a1, nullptr);
    double before = 0, after = 0;
    std::printf("line\trole\tenergy_keV\tchannel\tcentroid_sd_keV\tarea\tresidual_keV\trefit_residual_keV\tleave_one_out_keV\n");
    for (const auto& p : points) {
        const bool anchor = p.line->anchor && p.fit.ch >= CH_MIN;
        const double c = p.fit.ch, e = p.line->e, old = a0 + a1 * c - e, now = all.a + all.b * c - e;
        const Scale rest = solve(points, a1, p.line);
        std::printf("%s\t%s\t%.3f\t%.3f\t%.3f\t%.0f\t%.3f\t%.3f\t%.3f\n", p.line->name, anchor ? "anchor" : "holdout", e, c, a1 * p.fit.sd,
                    p.fit.area, old, now, anchor ? rest.a + rest.b * c - e : NAN);
        if (anchor) { before += old * old; after += now * now; }
    }
    std::printf("# anchors %d, A0 %.6f, A1 %.9f, chi2 %.2f, anchor RMS %.3f -> %.3f keV\n", all.n, all.a, all.b, all.chi2,
                std::sqrt(before / std::max(all.n, 1)), std::sqrt(after / std::max(all.n, 1)));
}
