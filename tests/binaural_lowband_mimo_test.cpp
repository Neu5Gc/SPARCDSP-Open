#include "Measurements/BinauralLowBandMimo.h"
#include "Measurements/BinauralMimoMetrics.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>

namespace {
using namespace acoustic;
using Signal = std::vector<float>;
using Channels = std::vector<BinauralMimoChannel>;
using Settings = BinauralLowBandMimoSettings;
using Result = BinauralLowBandMimoResult;
constexpr double rate = 48000, pi = std::numbers::pi;

void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
void near(double a, double b, double tol, const char* what) {
    expect(std::abs(a-b) <= tol, what);
}

BinauralMimoChannel fixture(const std::string& id, const std::string& name) {
    std::ifstream f("assets/ResponseDefaults/"+name, std::ios::binary);
    std::vector<unsigned char> data(std::istreambuf_iterator<char>(f), {});
    auto word = [&](size_t i) {
        return unsigned(data.at(i)) | (unsigned(data.at(i+1)) << 8);
    };
    auto dword = [&](size_t i) { return word(i) | (word(i+2) << 16); };
    auto tag = [&](size_t i) { return std::string(data.begin()+i, data.begin()+i+4); };
    expect(data.size() >= 44 && tag(0) == "RIFF" && tag(8) == "WAVE", "WAV header");
    unsigned channels = 0;
    BinauralMimoChannel x;
    x.id = id;
    for (size_t i = 12; i+8 <= data.size();) {
        const auto key = tag(i);
        const size_t bytes = dword(i+4);
        i += 8;
        expect(i+bytes <= data.size(), "truncated WAV");
        if (key == "fmt ") {
            channels = word(i+2);
            expect(bytes >= 16 && word(i) == 3 && dword(i+4) == rate && word(i+14) == 32 &&
                   channels == (id == "DTU" ? 2u : 1u), "expected float32 fixture");
        } else if (key == "data") {
            expect(channels && bytes && bytes%(4*channels) == 0, "invalid WAV data");
            // IoSR is one measured left ear. Duplicating it tests a rank-one
            // input, and cannot establish spatial performance on a second ear.
            for (size_t n = i; n < i+bytes; n += 4*channels)
                for (unsigned e = 0; e < 2; ++e)
                    x.ears[e].push_back(std::bit_cast<float>(dword(n+4*(e%channels))));
        }
        i += bytes+(bytes&1);
    }
    for (int e = 0; e < 2; ++e) {
        const auto& v = x.ears[e];
        expect(!v.empty(), "empty WAV");
        x.directSamples[e] = std::max_element(v.begin(), v.end(),
            [](float a, float b){ return std::abs(a) < std::abs(b); })-v.begin();
    }
    return x;
}

Channels room(int n, double fs = rate, double frequency = 32) {
    Channels set(n);
    for (int j = 0; j < n; ++j) {
        auto& c = set[j];
        c.id = "S"+std::to_string(j);
        for (int e = 0; e < 2; ++e) {
            const bool same = j%2 == e;
            const int d = int(fs*(.002+.0004*j+(same ? 0 : .00025)));
            c.directSamples[e] = d;
            Signal& x = c.ears[e];
            x.resize(size_t(.62*fs));
            x[d] = same ? 1.f : .48f;
            x[d+int(.002*fs)] = -.075f;
            for (int i = d+int(.009*fs); i < int(x.size()); ++i) {
                const double t = (i-d)/fs-.009;
                const double mode = (same ? 1 : .15)*std::sin(2*pi*frequency*t+.12*j);
                x[i] = float(.003*rate/fs*std::exp(-std::log(1000.)*t/.54)*mode);
            }
        }
    }
    return set;
}

void roots() {
    const auto root = exactQuadraticPositiveUpperRoot;
    near(root(1, 0, -4), 2, 1e-14, "quadratic");
    near(root(1e300, 0, -1e-300), 1e-300, 1e-312, "extreme scale");
    const double balanced = root(1e300, 1, -1e-300);
    near(balanced, 6.180339887498949e-301, 1e-315, "balanced quadratic");
    expect(root(1e-300, 1e300, -1e-300) == 0 &&
           std::isinf(root(1e-300, -1e300, -1e-300)) &&
           root(1e300, 1e300, -1e-300) == 0, "unrepresentable roots");
    std::cout << "balanced root " << std::setprecision(16) << balanced << std::setprecision(10) << '\n';
    near(root(1, -3, -4), 4, 1e-14, "positive branch");
    near(root(0, 2, -3), 1.5, 0, "linear");
    near(root(-1, 3, -2), 1, 1e-14, "concave first crossing");
    near(root(1, 1e14, -1), 1e-14, 1e-28, "small root");
    near(root(1, -2, 0), 2, 0, "zero margin inward");
    near(root(1, 0, 0), 0, 0, "zero margin tangent");
    near(root(-1, 1, 0), 0, 0, "zero margin outward");
    near(root(1, -3, 1), 0, 0, "infeasible");
    for (double v : {root(0, -1, -1), root(0, 0, 0), root(-1, -1, -2),
                     root(-1, 2, -1), root(-1, 1, -2)})
        expect(std::isinf(v), "unbounded feasible interval");
}

void bounds(const LundebyCrossover& c, bool converged = true) {
    expect(c.converged == converged && (!converged || (c.iterations >= 2 &&
           c.crossoverSeconds < c.observedSupportSeconds)) && c.crossoverSeconds > 0 &&
           c.crossoverSeconds <= c.observedSupportSeconds &&
           c.observedSupportSeconds <= c.fileSeconds && c.slopeDbPerSec < 0, "Lundeby support");
}

void decayAndDelay() {
    std::mt19937 engine(71);
    std::normal_distribution<double> random;
    Signal x(48000);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = float(random(engine)*std::pow(.001, i/(rate*.45))+.001*random(engine));
    auto c = estimateLundebyCrossover(x, rate);
    bounds(c);
    std::cout << "noisy cross/T60 (s) " << c.crossoverSeconds << " " << c.estimatedT60Seconds;
    near(c.crossoverSeconds, .45, .025, "noisy intersection");
    near(c.estimatedT60Seconds, .45, .025, "noisy T60");
    x.resize(12000);
    c = estimateLundebyCrossover(x, rate);
    bounds(c, false);
    std::cout << " truncated converged=" << c.converged << " cross/s " << c.crossoverSeconds << "/" << c.observedSupportSeconds << '\n';
    x.resize(16384);
    bounds(estimateLundebyCrossover(x, rate), false);
    Signal y(16384);
    for (int i = 0; i < 12000; ++i) y[i+53] = x[i];
    near(computeWeightedCrossSpectrumGroupDelay(x, y), 53000/rate, 1e-7, "delay sign/units");
    for (int i = 0; i < 12000; ++i) y[i+303] += .52f*x[i];
    std::array<double, 3> delay{};
    std::cout << "group delay ms";
    for (int i = 0; i < 3; ++i) {
        delay[i] = computeWeightedCrossSpectrumGroupDelay(x, y, rate, 20, 150, 16384u << i);
        std::cout << " " << delay[i];
    }
    const auto [lo, hi] = std::minmax_element(delay.begin(), delay.end());
    std::cout << " spread " << *hi-*lo << '\n';
    expect(*hi-*lo < .001, "group delay grid dependence");
}

void spatial() {
    BinauralMimoChannel a;
    for (auto& x : a.ears) {
        x.resize(24000);
        x[0] = 1;
        x[6000] = 1;
    }
    auto b = a;
    b.ears[1][6000] = 0;
    b.ears[1][6120] = 1;
    const auto shifted = measureLateLowBandSpatialMetrics(a, b);
    std::cout << "shift (us, peak, hop) " << shifted.itdUs.delta << " "
              << shifted.ccfPeakAfter << " " << shifted.peakHoppingDetected;
    expect(shifted.ccfPeakAfter > .99 && !shifted.peakHoppingDetected, "real shift misclassified");
    near(shifted.itdUs.delta, 2500, 1, "shift accuracy");
    b.ears[1][16000] = .9f;
    const auto mixed = measureLateLowBandSpatialMetrics(a, b);
    expect(mixed.ccfPeakAfter >= .55 && mixed.ccfPeakAfter <= .85 &&
           !mixed.competingLobeHop && !mixed.peakHoppingDetected, "moderate real shift");
    near(mixed.itdUs.delta, 2500, 1, "moderate shift accuracy");
    b.ears[1][16000] = 0;
    b.ears[0][6000] = .1f;
    b.ears[1][6120] = 0;
    b.ears[1][5760] = .07f;
    b.ears[1][6240] = .068f;
    const auto hop = measureLateLowBandSpatialMetrics(a, b);
    std::cout << " dual (us, peak, ratio, local, dB, hop) " << hop.itdUs.delta << " "
              << hop.ccfPeakAfter << " " << hop.secondPeakRatioAfter << " "
              << hop.localPeakAfter << " " << hop.lateBandEnergyDeltaDb << " "
              << hop.peakHoppingDetected << '\n';
    expect(hop.peakHoppingDetected && hop.secondPeakRatioAfter >= .85, "ambiguous peak missed");
    auto scaled = b;
    for (auto& ear : scaled.ears) for (auto& v : ear) v *= 10;
    const auto louder = measureLateLowBandSpatialMetrics(a, scaled);
    expect(louder.peakHoppingDetected && louder.competingLobeHop, "amplitude-dependent hop");
    near(louder.secondPeakRatioAfter, hop.secondPeakRatioAfter, 1e-6, "normalized lobe ratio");
    auto swapped = b;
    std::swap(swapped.ears[1][5760], swapped.ears[1][6240]);
    const auto flip = measureLateLowBandSpatialMetrics(b, swapped);
    expect(flip.itdUs.before < -4800 && flip.itdUs.after > 4800 && flip.competingLobeHop &&
           flip.peakHoppingDetected, "competing lobes switched");
    std::cout << "scaled x10 hop " << louder.peakHoppingDetected << " swapped us "
              << flip.itdUs.before << " -> " << flip.itdUs.after << " hop " << flip.competingLobeHop
              << " moderate us/ccf/hop " << mixed.itdUs.delta << "/" << mixed.ccfPeakAfter
              << "/" << mixed.peakHoppingDetected << '\n';
    b.ears[1][16000] = .25f; // Unrelated energy outside the lag search interval.
    const auto weak = measureLateLowBandSpatialMetrics(a, b);
    expect(weak.weakCorrelation && weak.peakHoppingDetected && weak.ccfPeakAfter < .5,
           "weak lobe switch missed");
    std::cout << "weak peak " << weak.ccfPeakAfter << " hop " << weak.peakHoppingDetected << '\n';
}

double relative(const Result& a, const Result& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.deltaFilters.size(); ++i)
        for (size_t j = 0; j < a.deltaFilters.size(); ++j) {
            const auto& x = a.deltaFilters[i][j]; const auto& y = b.deltaFilters[i][j];
            expect(x.size() == y.size(), "filter lengths differ");
            for (size_t k = 0; k < x.size(); ++k) {
                num += (x[k]-y[k])*(x[k]-y[k]);
                den += x[k]*x[k];
            }
        }
    return std::sqrt(num/den);
}

Result run(const Channels& c, const Settings& s, double fs = rate) {
    auto r = designBinauralLowBandMimo(c, fs, s);
    expect(bool(r), r.error);
    expect(r.minDiagonalModulus >= .05 && r.minDeterminantModulus >= .05, "minimum phase margin");
    expect(!r.report.empty() && r.addedDelaySamples == 0 && fs/r.stride >= std::max(1000., 6*s.highHz),
           "alignment/basis rate");
    expect(r.maxCoherentRowDriveDb <= s.maxRowDriveDb+1e-4 &&
           r.maxEqualPhaseRowDriveDb <= s.maxRowDriveDb+1e-4 &&
           r.maxRssRowDriveDb <= s.maxRowDriveDb+1e-4, "row drive");
    for (size_t p = 0; p < c.size(); ++p) {
        if (c[p].excluded) continue;
        const auto& fit = r.fits[p];
        expect(fit.linear+2*fit.quadratic <= 1e-10*fit.constant, "residual slope at one");
        for (int e = 0; e < 2; ++e) {
            const auto d = c[p].directSamples[e];
            const auto& x = c[p].ears[e]; const auto& y = r.responses[p].ears[e];
            expect(d == r.responses[p].directSamples[e] && y.size() >= x.size(), "alignment");
            const size_t end = std::min(size_t(d+fs*s.earlyProtectMs/1000)+1, x.size());
            expect(std::equal(x.begin(), x.begin()+end, y.begin()), "protected samples");
            for (size_t j = 0; j < c.size(); ++j) {
                const auto& f = r.deltaFilters[j][p];
                if (f.empty()) continue;
                const auto& source = c[j].ears[e];
                const size_t first = std::find_if(source.begin(), source.end(),
                    [](float v){return v != 0;})-source.begin();
                for (size_t i = 0; i+first < end && i < f.size(); ++i)
                    expect(f[i] == 0, "noncausal support");
            }
        }
    }
    return r;
}

// Re-evaluate the fitted objective using only the returned float BRIRs and
// the primary target. This deliberately does not use A, x or the drive FFT.
void checkModel(const Channels& c, const Result& result, const Settings& s) {
    for (size_t p = 0; p < c.size(); ++p) {
        const auto& fit = result.fits[p];
        const double alpha = result.appliedAlpha;
        const double predicted = fit.constant + alpha*(fit.linear+alpha*fit.quadratic);
        double observed = 0;
        for (int e = 0; e < 2; ++e) {
            const auto& h = c[p].ears[e];
            const auto& y = result.responses[p].ears[e];
            const auto lp = mimo_detail::band(h, rate, s.lowHz, s.highHz);
            const auto filteredOutput = mimo_detail::band(y, rate, s.lowHz, s.highHz);
            const double edge = c[p].directSamples[e]+s.earlyProtectMs*rate/1000;
            const int end = int(std::round(fit.analysisEndSeconds[e]*rate));
            for (int i = int(edge)+1; i < end; i += result.stride) {
                const int width = std::min(result.stride, end-i), n = i+width/2;
                const double t = (n-edge)*1000/rate;
                const double gain = std::pow(.001, t/s.targetLateT60Ms);
                const double blend = .5*(1-std::cos(pi*std::min(1., t/s.transitionMs)));
                const double residual = filteredOutput[n]-(1-(1-gain)*blend)*lp[n];
                const double weighted = residual*(.2+.8*std::min(1., t/80));
                observed += weighted*weighted*width/result.stride;
            }
        }
        expect(observed < fit.constant && predicted < fit.constant && std::abs(observed-predicted) < 1e-5*fit.constant,
               "predicted versus reconstructed objective");
    }
}

// Independent two-drive determinant expansion (no use of solver LU).
void checkPairWinding(const Result& result) {
    const size_t n = 2*result.driveFftSize;
    std::array<mimo_detail::Spectrum, 4> f;
    for (int j = 0; j < 2; ++j) for (int p = 0; p < 2; ++p) {
        auto& a = f[j*2+p];
        a.resize(n);
        const auto& d = result.deltaFilters[j][p];
        std::copy(d.begin(), d.end(), a.begin());
        if (p == j) a[0] += 1.;
        mimo_detail::fft(a);
    }
    double phase = 0, minimum = 1;
    const auto det = [&](size_t k) { return f[0][k]*f[3][k]-f[1][k]*f[2][k]; };
    for (size_t k = 0; k < n; ++k) {
        minimum = std::min(minimum, std::abs(det(k)));
        phase += std::arg(det((k+1)%n)/det(k));
    }
    expect(minimum >= .05 && minimum >= result.minDeterminantModulus &&
           std::abs(phase) < 1e-7, "independent two-drive determinant");
    std::cout << "two-drive winding " << std::llround(phase/(2*pi)) << " min det "
              << result.minDeterminantModulus << " grid " << minimum << '\n';
}

void solvers() {
    const auto c = room(2);
    Settings s;
    s.regularization = .01; // Stress conditioning and force the tight drive clamp.
    s.analysisHorizonMs = 95;
    s.filterLengthMs = 70;
    s.maxRowDriveDb = 30;
    s.solverMode = SolverMode::Cholesky;
    const auto a = run(c, s);
    expect(a.solverUsed == SolverMode::Cholesky, "forced primal");
    checkPairWinding(a);
    s.solverMode = SolverMode::Woodbury;
    const auto b = run(c, s);
    s.solverMode = SolverMode::ConjugateGradient;
    const auto d = run(c, s);
    std::cout << "relative primal/dual " << relative(a, b) << " primal/PCG " << relative(a, d)
              << " iterations " << d.cgIterations << " residual " << d.fits[0].relativeResidual << '\n';
    expect(relative(a, b) < 1e-7 && relative(a, d) < 1e-7 && d.cgIterations > 0 &&
           d.fits[0].relativeResidual <= 1e-10, "solver disagreement");
    s.solverMode = SolverMode::Auto;
    s.filterLengthMs = 125;
    expect(run(c, s).solverUsed == SolverMode::Woodbury, "automatic dual");
    s.maxRowDriveDb = 1.5;
    const auto cap = run(c, s);
    checkModel(c, cap, s);
    std::cout << "tight cap alpha " << cap.appliedAlpha << " L1/equal/RSS "
              << cap.maxCoherentRowDriveDb << " " << cap.maxEqualPhaseRowDriveDb << " "
              << cap.maxRssRowDriveDb << '\n';
    expect(cap.clampedByHeadroom && cap.appliedAlpha > 0 &&
           cap.appliedAlpha <= cap.analyticAlphaBound && cap.maxCoherentRowDriveDb <= 1.5+1e-12 &&
           cap.maxCoherentRowDriveDb > 1.499, "tight cap accuracy");
    // Locate all competing peaks by FFT. Use an independent direct DTFT of
    // the actual taps at half bins, the audit frequency and golden-section points.
    double peak = 0, peakHz = 0, audit = 0;
    for (size_t j = 0; j < cap.deltaFilters.size(); ++j) {
        const auto& row = cap.deltaFilters[j];
        std::vector<double> drive(cap.driveFftSize/2+1);
        for (size_t p = 0; p < row.size(); ++p) {
            mimo_detail::Spectrum f(cap.driveFftSize);
            std::copy(row[p].begin(), row[p].end(), f.begin());
            if (j == p) f[0] += 1.;
            mimo_detail::fft(f);
            for (size_t k = 0; k < drive.size(); ++k) drive[k] += std::abs(f[k]);
        }
        auto dtft = [&](double hz) {
            double sum = 0;
            const auto w = std::polar(1., -2*pi*hz/rate);
            for (size_t p = 0; p < row.size(); ++p) {
                std::complex<double> value = p == j ? 1. : 0., power = 1;
                for (double v : row[p]) {
                    value += power*v;
                    power *= w;
                }
                sum += std::abs(value);
            }
            if (sum > peak) { peak = sum; peakHz = hz; }
            return sum;
        };
        audit = std::max(audit, dtft(31.19751));
        const double df = rate/cap.driveFftSize;
        const double threshold = .99 * *std::max_element(drive.begin(), drive.end());
        for (size_t k = 1; k+1 < drive.size(); ++k) {
            if (drive[k] < threshold || drive[k] < drive[k-1] || drive[k] < drive[k+1]) continue;
            dtft((k-.5)*df);
            dtft((k+.5)*df);
            double lo = (k-1)*df, hi = (k+1)*df;
            for (int i = 0; i < 38; ++i) {
                const double h = (hi-lo)*.3819660112501051;
                if (dtft(lo+h) > dtft(hi-h)) hi -= h;
                else lo += h;
            }
        }
    }
    const double peakDb = 20*std::log10(peak);
    std::cout << std::setprecision(13) << "continuous peak dB/Hz " << peakDb << "/" << peakHz
              << " at 31.19751 Hz " << 20*std::log10(audit) << std::setprecision(10) << '\n';
    expect(peakDb <= 1.5 && peakDb > 1.498, "continuous headroom");
}

void basis() {
    // A single coefficient exposes the kernel itself up to a scalar and shift.
    Settings s;
    s.filterLengthMs = .5;
    s.highHz = 250;
    auto c = room(1);
    const auto out = run(c, s);
    const auto& f = out.deltaFilters[0][0];
    expect(f.size() > 193 && std::all_of(f.begin(), f.begin()+193, [](double x){return x == 0;}),
           "kernel prefix");
    mimo_detail::Spectrum z(65536);
    std::copy(f.begin(), f.end(), z.begin());
    mimo_detail::fft(z);
    double pass = 0, stop = 0;
    for (size_t k = 0; k < z.size()/2; ++k) {
        const auto hz = k*rate/z.size();
        if (hz >= 20 && hz <= 250) pass = std::max(pass, std::abs(z[k]));
        if (hz >= 1000 && hz <= 4000) stop = std::max(stop, std::abs(z[k]));
    }
    std::cout << "kernel stop/pass dB " << 20*std::log10(stop/pass) << '\n';
    expect(pass > 0 && stop/pass <= .0001, "basis stopband");
}

void fixtureQa(const BinauralMimoChannel& input) {
    const Channels c{input};
    const auto r = run(c, {});
    auto qa = evaluateBinauralMimoQa(c, r.responses);
    expect(bool(qa), qa.error);
    const auto& q = qa.channels.front();
    const auto& fit = r.fits[0];
    checkModel(c, r, {});
    std::cout << input.id << " J " << fit.constant << " -> "
              << fit.constant+r.appliedAlpha*(fit.linear+r.appliedAlpha*fit.quadratic)
              << " offset " << r.addedDelaySamples << " direct us "
              << q.directItd.beforeUs << " -> " << q.directItd.afterUs << " late us "
              << q.late.itdUs.before << " -> " << q.late.itdUs.after << " IACC "
              << q.late.iacc.before << " -> " << q.late.iacc.after << " hop "
              << q.late.peakHoppingDetected << " coherent/RSS " << r.maxCoherentRowDriveDb
              << "/" << r.maxRssRowDriveDb << " alpha " << r.appliedAlpha << '\n';
    for (int e = 0; e < 2; ++e) {
        const auto& l = q.lundeby[e]; const auto& m = q.midband[e];
        std::cout << "  " << e << " cross/support/file " << l.crossoverSeconds << "/"
                  << l.observedSupportSeconds << "/" << l.fileSeconds << " converged " << l.converged << " iter " << l.iterations
                  << " early RMS(250/20) " << q.early[e].rmsDb << "/" << q.earlyFullBand[e].rmsDb
                  << " pre dB " << m.beforeDb << " -> " << m.afterDb << " wave " << m.maxAbsPreDirectDelta
                  << " leak " << m.stopbandLeakageDb << " late dB " << q.late.earEnergyDeltaDb[e]
                  << " GD ms " << q.groupDelayChangeMs[e] << '\n';
        bounds(l, input.id != "DTU");
        expect(fit.lundebyConverged[e] == l.converged, "crossover status");
        const auto wide = estimateLundebyCrossover(input.ears[e]);
        expect(wide.crossoverSeconds <= wide.observedSupportSeconds &&
               wide.observedSupportSeconds <= wide.fileSeconds, "wideband support");
        expect(r.fits[0].analysisEndSeconds[e] <= l.crossoverSeconds &&
               q.early[e].rmsDb < .05 && q.earlyFullBand[e].rmsDb < .05 &&
               std::abs(q.directItd.deltaUs) < 1 && std::abs(m.deltaDb) <= 1e-4 &&
               m.maxAbsPreDirectDelta == 0 && m.stopbandLeakageDb < -80, "fixture invariant");
    }
}


// Replay a single-ear design through the original (untrained) opposite ear.
Signal replay(const Channels& c, const Result& r, size_t p, int e) {
    size_t count = c[p].ears[e].size();
    for (size_t j = 0; j < c.size(); ++j)
        count = std::max(count, c[j].ears[e].size()+r.deltaFilters[j][p].size()-1);
    mimo_detail::Spectrum output(std::bit_ceil(count));
    for (size_t j = 0; j < c.size(); ++j) {
        mimo_detail::Spectrum a(output.size()), b(output.size());
        std::copy(c[j].ears[e].begin(), c[j].ears[e].end(), a.begin());
        std::copy(r.deltaFilters[j][p].begin(), r.deltaFilters[j][p].end(), b.begin());
        mimo_detail::fft(a); mimo_detail::fft(b);
        for (size_t k = 0; k < output.size(); ++k) output[k] += a[k]*b[k];
    }
    mimo_detail::fft(output, true);
    auto y = c[p].ears[e];
    y.resize(count);
    for (size_t i = 0; i < count; ++i) y[i] += output[i].real();
    return y;
}

Channels mismatch() {
    // Equal left observations cannot distinguish the two drives. On the
    // right a second mode changes sign across the two source positions.
    auto set = room(2);
    set[1].ears[0] = set[0].ears[0];
    set[1].directSamples[0] = set[0].directSamples[0];
    auto right = room(2, rate, 37)[1];
    for (int j = 0; j < 2; ++j) {
        set[j].ears[1] = right.ears[1];
        set[j].directSamples[1] = right.directSamples[1];
        if (j) for (size_t i = size_t(.009*rate)+size_t(right.directSamples[1]); i < right.ears[1].size(); ++i)
            set[j].ears[1][i] *= -1;
    }
    return set;
}

void comparison(const Channels& c, const Settings& s, const LateLowBandSpatialMetrics& both,
                bool distinctModes) {
    auto left = c;
    for (auto& x : left) {
        x.ears[1] = x.ears[0];
        x.directSamples[1] = x.directSamples[0];
    }
    const auto mono = run(left, s);
    auto y = c[0];
    for (int e = 0; e < 2; ++e) y.ears[e] = replay(c, mono, 0, e);
    auto one = measureLateLowBandSpatialMetrics(c[0], y, rate, s.lowHz, s.highHz);
    std::cout << "  single-ear transfer L/R dB " << one.earEnergyDeltaDb[0]
              << "/" << one.earEnergyDeltaDb[1] << '\n';
    if (!distinctModes) {
        expect(one.earEnergyDeltaDb[1]-both.earEnergyDeltaDb[1] > 6, "shared mode transfer gap");
        return;
    }
    expect(both.earEnergyDeltaDb[0] < -6 && both.earEnergyDeltaDb[1] < -6 &&
           one.earEnergyDeltaDb[0] < -6 && one.earEnergyDeltaDb[1] > -3 &&
           both.earEnergyDeltaDb[1]+6 < one.earEnergyDeltaDb[1], "binaural subspace mismatch");
}

void edgeCases() {
    // Positive controls: these metrics must respond to actual damage, too.
    const auto control = room(1).front();
    auto altered = control;
    altered.ears[0][48] = .1f;
    const auto pre = measureMidbandPreRinging(control.ears[0], altered.ears[0], 96);
    expect(pre.maxAbsPreDirectDelta > .09 && pre.deltaDb > 1 && pre.stopbandLeakageDb > -80,
           "pre-direct change missed");
    altered.ears[0][96] *= .5f;
    const auto early = measureEarlySpectrumError(control.ears[0], altered.ears[0], 96);
    expect(early.rmsDb > 4 && early.maxAbsDb > 5, "early change missed");
    altered = control;
    auto& right = altered.ears[1];
    std::rotate(right.begin(), right.end()-3, right.end());
    altered.directSamples[1] += 3;
    near(measureDirectItdUs(control, altered).deltaUs, 62.5, 1e-6, "direct lag change missed");
    auto x = room(2, 8000);
    Settings s;
    s.filterLengthMs = 30;
    s.analysisHorizonMs = 120;
    expect(!designBinauralLowBandMimo({}) && !designBinauralLowBandMimo(Channels(17)) &&
           !designBinauralLowBandMimo(x, 7999) && !designBinauralLowBandMimo(x, 192001),
           "range validation");
    auto bad = s;
    bad.highHz = 251;
    expect(!designBinauralLowBandMimo(x, 8000, bad), "high cutoff");
    bad = s;
    bad.regularization = 0;
    expect(!designBinauralLowBandMimo(x, 8000, bad), "singular penalty");
    bad = s;
    bad.earlyProtectMs = 3;
    expect(!designBinauralLowBandMimo(x, 8000, bad), "insufficient protection");
    auto invalid = x;
    invalid[0].ears[0][0] = std::numeric_limits<float>::quiet_NaN();
    expect(!designBinauralLowBandMimo(invalid, 8000, s), "nonfinite IR");
    invalid = x;
    invalid[0].directSamples[1] = -1;
    expect(!designBinauralLowBandMimo(invalid, 8000, s), "invalid arrival");
    invalid = x;
    invalid[0].excluded = invalid[1].excluded = true;
    expect(!designBinauralLowBandMimo(invalid, 8000, s), "all excluded");
    invalid[1].excluded = false;
    auto keep = run(invalid, s, 8000);
    expect(keep.responses[0].ears == x[0].ears && keep.deltaFilters[0][1].empty() &&
           keep.deltaFilters[1][0].empty(), "excluded channel changed");
    int calls = 0;
    auto stopped = designBinauralLowBandMimo(x, 8000, s, [&]{ return ++calls == 9; });
    expect(!stopped && stopped.cancelled && !stopped.error.empty() && stopped.responses.empty() &&
           stopped.deltaFilters.empty(), "one-shot cancellation");
    expect(evaluateBinauralMimoQa(x, x, 8000, 20, 150, []{return true;}).cancelled, "QA cancellation");
    expect(!evaluateBinauralMimoQa(x, {}, 8000), "bad QA dimensions");
    bool rejected = false;
    try { computeWeightedCrossSpectrumGroupDelay(x[0].ears[0], x[0].ears[1], 8000, 20, 150, 1000); }
    catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected, "invalid FFT grid");
    // Unequal support, a fractional reference and an arbitrarily early onset.
    x[0].directSamples[0] += .5;
    x[1].ears[1][1] = 1e-8f;
    x[1].ears[0].resize(500);
    const auto result = run(x, s, 8000);
    for (int e = 0; e < 2; ++e) {
        const auto& y = result.responses[0].ears[e];
        // Independent direct sums around the early boundary and past the
        // original end catch circular convolution and spurious time shifts.
        for (size_t i = 0; i < y.size(); i += i < 80 ? 1 : 107) {
            double value = i < x[0].ears[e].size() ? x[0].ears[e][i] : 0.;
            for (size_t j = 0; j < x.size(); ++j) {
                const auto& f = result.deltaFilters[j][0];
                const auto& h = x[j].ears[e];
                for (size_t k = 0; k < h.size() && k <= i; ++k)
                    if (i-k < f.size()) value += f[i-k]*h[k];
            }
            near(y[i], value, 1e-7, "linear convolution");
        }
    }
    auto high = room(1, 192000);
    run(high, s, 192000);
    auto many = room(16, 8000);
    s.filterLengthMs = 1;
    s.analysisHorizonMs = 30;
    run(many, s, 8000);
}

Channels delayedMode() {
    Channels c(1);
    for (int e = 0; e < 2; ++e) {
        auto& x = c[0].ears[e];
        c[0].directSamples[e] = 96;
        x.resize(6576);
        x[96] = 1;
        for (size_t n = 3600; n < x.size(); ++n) {
            const double t = (n-3600)/rate;
            x[n] = float(.01*std::exp(-20*t)*std::sin(2*pi*32*t));
        }
    }
    return c;
}

void minimumPhase() {
    const auto input = delayedMode();
    const auto r = run(input, {});
    checkModel(input, r, {});
    expect(r.clampedByMinimumPhase && r.appliedAlpha > 0 && r.appliedAlpha < r.analyticAlphaBound,
           "delayed mode should require minimum-phase clamp");
    const auto& f = r.deltaFilters[0][0];
    expect(!f.empty() && f.front() == 0, "strictly proper correction");
    // Independent contour and causal real-cepstrum reconstruction on a much
    // finer grid, including negative frequencies and the wrap back to DC.
    constexpr size_t n = 1u << 21;
    mimo_detail::Spectrum z(n);
    std::copy(f.begin(), f.end(), z.begin());
    z[0] += 1;
    mimo_detail::fft(z);
    double phase = 0, minimum = 1, maxStep = 0;
    for (size_t k = 0; k < n; ++k) {
        const double step = std::arg(z[(k+1)%n]/z[k]);
        maxStep = std::max(maxStep, std::abs(step));
        phase += step;
        minimum = std::min(minimum, std::abs(z[k]));
    }
    const double winding = phase/(2*pi);
    expect(std::abs(winding) < 1e-8 && maxStep < pi/2 && minimum >= .05 &&
           r.minDiagonalModulus <= minimum && r.minDeterminantModulus <= minimum,
           "independent winding/modulus");
    for (auto& v : z) v = std::log(std::abs(v));
    mimo_detail::fft(z, true);
    for (size_t k = 1; k < n/2; ++k) z[k] *= 2;
    std::fill(z.begin()+n/2+1, z.end(), 0.);
    mimo_detail::fft(z);
    for (auto& v : z) v = std::exp(v);
    mimo_detail::fft(z, true);
    double error = 0;
    for (size_t k = 0; k < n; ++k) error += std::norm(z[k]-(k < f.size() ? f[k] : 0.)-(k == 0 ? 1. : 0.));
    const auto late = measureLateLowBandSpatialMetrics(input.front(), r.responses.front());
    std::cout << "minimum phase drive/alpha " << r.analyticAlphaBound << "/" << r.appliedAlpha
              << " diag/det/grid " << r.minDiagonalModulus << "/" << r.minDeterminantModulus
              << "/" << minimum << " winding " << std::llround(winding)
              << " cepstrum L2 " << std::sqrt(error) << " late dB " << late.lateBandEnergyDeltaDb << '\n';
    expect(std::sqrt(error) < 1e-9 && late.lateBandEnergyDeltaDb <= 0, "cepstral check or late boost");
}

void identityAndArrival() {
    Channels x(1);
    for (auto& ear : x[0].ears) {
        ear.resize(5000);
        ear[0] = ear[4999] = 1;
    }
    Settings s;
    s.maxRowDriveDb = 0;
    const auto r = run(x, s);
    const auto same = measureLateLowBandSpatialMetrics(x[0], r.responses[0]);
    auto padded = x[0];
    for (auto& ear : padded.ears) ear.resize(25000);
    const auto extended = measureLateLowBandSpatialMetrics(x[0], padded);
    std::cout << "identity alpha " << r.appliedAlpha << " length " << r.responses[0].ears[0].size()
              << " late dB exact/padded " << same.lateBandEnergyDeltaDb << "/"
              << extended.lateBandEnergyDeltaDb << '\n';
    expect(r.appliedAlpha == 0 && r.deltaFilters[0][0].empty() && r.responses[0].ears == x[0].ears &&
           same.lateBandEnergyDeltaDb == 0 && extended.lateBandEnergyDeltaDb == 0, "identity ring-out");
    BinauralMimoChannel a;
    for (auto& v : a.ears) {
        v.resize(256);
        v[96] = 1;
    }
    a.directSamples = {96, 96};
    a.ears[1][120] = 2;
    auto b = a;
    std::swap(b.ears[1][96], b.ears[1][99]);
    const auto fixed = measureDirectItdUs(a, b);
    b.directSamples[1] = 99;
    const auto updated = measureDirectItdUs(a, b);
    near(fixed.deltaUs, 62.5, .001, "reflection, unchanged reference");
    near(updated.deltaUs, 62.5, .001, "reflection, updated reference");
    std::cout << "direct shift fixed/updated us " << fixed.deltaUs << "/" << updated.deltaUs << '\n';
}

Channels multi(int n) {
    auto c = room(n, rate, 35);
    for (double f : {65., 95., 130.}) {
        const auto extra = room(n, rate, f);
        for (int j = 0; j < n; ++j) for (int e = 0; e < 2; ++e) {
            auto& v = c[j].ears[e];
            for (size_t i = size_t(c[j].directSamples[e]) + 432; i < v.size(); ++i)
                v[i] += extra[j].ears[e][i];
        }
    }
    return c;
}

// Check each component in its own +/-5 Hz neighborhood as well as the
// entire late band. A strong mode must not conceal amplification elsewhere.
void modeLevels(const BinauralMimoChannel& before, const BinauralMimoChannel& after, double high) {
    for (int e = 0; e < 2; ++e) {
        auto x = before.ears[e];
        x.resize(after.ears[e].size());
        const auto h = mimo_detail::band(x, rate, 20, high);
        const auto y = mimo_detail::band(after.ears[e], rate, 20, high);
        const size_t start = size_t(std::max(before.directSamples[0], before.directSamples[1])+.08*rate);
        const size_t n = std::bit_ceil(y.size());
        mimo_detail::Spectrum a(n), b(n);
        std::copy(h.begin()+start, h.end(), a.begin());
        std::copy(y.begin()+start, y.end(), b.begin());
        mimo_detail::fft(a);
        mimo_detail::fft(b);
        std::cout << " ear" << e << " modes";
        for (int f : {35, 65, 95, 130}) {
            double base = 0, corrected = 0;
            for (size_t k = size_t(std::ceil((f-5)*n/rate)); k <= (f+5)*n/rate; ++k) {
                base += std::norm(a[k]);
                corrected += std::norm(b[k]);
            }
            const double change = 10*std::log10(corrected/base);
            std::cout << " " << change;
            expect(change < -6, "individual simultaneous mode");
        }
    }
}

void sweep() {
    for (double high : {150., 200.}) for (int n : {1, 2}) {
        Settings s;
        s.highHz = high;
        for (int f : {32, 60, 90, 120, 140, 165, 0}) {
            if (f > high) continue;
            const auto c = f ? room(n, rate, f) : multi(n);
            const auto r = run(c, s);
            checkModel(c, r, s);
            std::cout << "sweep " << high << " N=" << n << " Hz="
                      << (f ? std::to_string(f) : "35+65+95+130");
            for (int p = 0; p < n; ++p) {
                const auto late = measureLateLowBandSpatialMetrics(c[p], r.responses[p], rate, 20, high);
                std::cout << " L/R " << late.earEnergyDeltaDb[0] << "/" << late.earEnergyDeltaDb[1];
                for (double db : late.earEnergyDeltaDb) expect(db < -6, "modal sweep reduction");
                if (!f) modeLevels(c[p], r.responses[p], high);
            }
            std::cout << '\n';
        }
    }
}

void synthetic() {
    for (double high : {150., 200.}) for (int n : {1, 2, 4}) {
        const auto c = room(n);
        Settings s;
        s.highHz = high;
        const auto r = run(c, s);
        checkModel(c, r, s);
        const auto m = measureLateLowBandSpatialMetrics(c[0], r.responses[0], rate, 20, high);
        std::cout << "N " << n << " high " << high << " alpha " << r.appliedAlpha << " row "
                  << r.maxCoherentRowDriveDb << "/" << r.maxRssRowDriveDb
                  << " late L/R dB " << m.earEnergyDeltaDb[0] << "/" << m.earEnergyDeltaDb[1]
                  << " rows " << r.fits[0].rows << " cg " << r.cgIterations << '\n';
        for (int p = 0; p < n; ++p) {
            const auto late = measureLateLowBandSpatialMetrics(c[p], r.responses[p], rate, 20, high);
            for (double db : late.earEnergyDeltaDb) expect(db < -6, "late energy reduction");
            near(measureDirectItdUs(c[p], r.responses[p]).deltaUs, 0, 1e-6, "synthetic direct ITD");
        }
        if (n == 1) expect(r.solverUsed == SolverMode::Cholesky, "automatic primal");
        if (n == 4) expect(r.solverUsed == SolverMode::ConjugateGradient, "automatic PCG");
        if (n == 2) {
            comparison(c, s, m, false);
            const auto separate = mismatch();
            const auto pair = run(separate, s);
            const auto both = measureLateLowBandSpatialMetrics(separate[0], pair.responses[0],
                                                                rate, 20, high);
            std::cout << "  distinct modes pair L/R dB " << both.earEnergyDeltaDb[0]
                      << "/" << both.earEnergyDeltaDb[1] << '\n';
            comparison(separate, s, both, true);
        }
    }
}
}

int main() {
    std::cout << std::setprecision(10) << std::unitbuf;
    try {
        roots();
        decayAndDelay();
        spatial();
        identityAndArrival();
        minimumPhase();
        solvers();
        basis();
        edgeCases();
        fixtureQa(fixture("DTU", "Anechoic/default_anechoic.wav"));
        fixtureQa(fixture("IoSR mono x2", "Bass/default_bass.wav"));
        synthetic();
        sweep();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED " << e.what() << '\n';
        return 1;
    }
}
