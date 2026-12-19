#include "BinauralMimoMetrics.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace acoustic {
namespace {
using Signal = std::vector<float>;
using Real = std::vector<double>;
using Complex = std::complex<double>;
using namespace mimo_detail;
constexpr double pi = std::numbers::pi;
void check(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
void validateSignal(const Signal& x, double rate) {
    check(rate >= 8000 && rate <= 192000 && !x.empty() && x.size() <= 4194304 &&
          std::all_of(x.begin(), x.end(), [](float f){ return std::isfinite(f); }),
          "Invalid MIMO rate, length or samples.");
}
void validatePair(const Signal& x, const Signal& y, double direct, double rate) {
    validateSignal(x, rate);
    validateSignal(y, rate);
    check(direct >= 0 && direct <= std::min(x.size(), y.size()) - 1, "Invalid direct time.");
}
double db(double power) { return 10 * std::log10(std::max(power, 1e-30)); }
double energy(const Real& x) { return std::inner_product(x.begin(), x.end(), x.begin(), 0.); }

// Bilinear Butterworth sections, conjugate pole pairs in increasing Q.
void butterworth(Real& x, double rate, double hz, int order, bool highpass) {
    const double w = 2*pi*hz/rate, c = std::cos(w);
    for (int i = 0; i < order/2; ++i) {
        const double t = std::sin(w)*std::cos((2*i+1)*pi/(2*order)), d = 1+t;
        const double b = (highpass ? 1+c : 1-c)/(2*d), a1 = -2*c/d, a2 = (1-t)/d;
        double z1 = 0, z2 = 0;
        for (double& v : x) {
            const double y = b*v + z1;
            z1 = (highpass ? -2 : 2)*b*v - a1*y + z2;
            z2 = b*v - a2*y;
            v = y;
        }
    }
}
}

namespace mimo_detail {
void validate(const BinauralMimoChannel& x, double rate) {
    for (int e = 0; e < 2; ++e) {
        const auto& s = x.ears[e];
        validateSignal(s, rate);
        check(x.excluded || (x.directSamples[e] >= 0 && x.directSamples[e] <= s.size()-1 &&
              std::any_of(s.begin(), s.end(), [](float v){ return v != 0; })),
              "Invalid or silent MIMO ear.");
    }
}
void fft(Spectrum& x, bool inverse) {
    const size_t n = x.size();
    check(std::has_single_bit(n), "FFT size must be a power of two.");
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n/2;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (size_t half = 1; half < n; half *= 2) {
        const auto step = std::polar(1., (inverse ? pi : -pi)/half);
        for (size_t base = 0; base < n; base += 2*half) {
            Complex w = 1;
            for (size_t k = 0; k < half; ++k) {
                if (k && !(k % 512)) w = std::polar(1., (inverse ? pi : -pi)*k/half);
                const auto a = x[base+k], b = x[base+half+k]*w;
                x[base+k] = a+b;
                x[base+half+k] = a-b;
                w *= step;
            }
        }
    }
    if (inverse) for (auto& z : x) z /= double(n);
}
Real band(const Signal& in, double rate, double low, double high) {
    return band(Real(in.begin(), in.end()), rate, low, high);
}
Real band(Real x, double rate, double low, double high) {
    check(low >= 0 && low < rate/2 && (high == 0 || (high > low && high < rate/2)),
          "Invalid MIMO filter band.");
    if (low) butterworth(x, rate, low, 2, true);
    if (high) butterworth(x, rate, high, 8, false);
    return x;
}
}

LundebyCrossover estimateLundebyCrossover(const Signal& ir, double rate, double low, double high) {
    validateSignal(ir, rate);
    LundebyCrossover out;
    out.fileSeconds = ir.size()/rate;
    size_t count = ir.size();
    while (count && !ir[count-1]) --count; // Exclude padded silence before filtering.
    out.observedSupportSeconds = count/rate;
    const auto x = band(ir, rate, low, high);
    if (count < 64) return out;
    const size_t width = std::min(count/16, size_t(std::round(rate*.01)));
    const size_t blocks = count/width;
    Real power(blocks);
    for (size_t n = 0; n < blocks*width; ++n) power[n/width] += x[n]*x[n]/width;
    const double dt = width/rate;
    const auto peak = size_t(std::max_element(power.begin(), power.end()) - power.begin());
    const double top = db(power[peak]);
    auto floorFrom = [&](size_t start) {
        return db(std::accumulate(power.begin()+start, power.end(), 0.)/(blocks-start));
    };
    double floor = floorFrom(blocks*9/10), previous = -1;
    for (int iteration = 1; iteration <= 30; ++iteration) {
        out.iterations = iteration;
        out.noiseFloorDb = floor;
        // Regress the decaying portion, omitting the direct spike and the
        // biased last 10 dB above background. Stop at the first floor region.
        double st = 0, sy = 0, stt = 0, sty = 0;
        int n = 0;
        for (size_t i = peak+1; i < blocks; ++i) {
            const double y = db(power[i]), t = (i+.5)*dt;
            if (y < floor+10) {
                if (n >= 3) break;
                continue;
            }
            if (y > top-2) continue;
            st += t; sy += y; stt += t*t; sty += t*y; ++n;
        }
        if (n < 3) break;
        const double slope = (n*sty-st*sy)/(n*stt-st*st);
        if (!(slope < 0)) break;
        const double intercept = (sy-slope*st)/n;
        const double cross = (floor-intercept)/slope;
        if (!(cross > peak*dt)) break;
        out.slopeDbPerSec = slope;
        out.estimatedT60Seconds = -60/slope;
        out.crossoverSeconds = std::min(cross, out.observedSupportSeconds);
        // An initial last-decile estimate alone cannot establish convergence.
        const double start = std::ceil((cross-10/slope)/dt);
        if (cross > out.observedSupportSeconds || start >= blocks-2) break;
        const double next = floorFrom(size_t(start));
        if (std::abs(previous-cross) < dt*.5 && std::abs(next-floor) < .5) {
            out.converged = true;
            break;
        }
        floor = .5*(next+floor);
        previous = cross;
    }
    return out;
}

namespace {
struct Moment { Complex h, t; };
Moment atFrequency(const Signal& s, double angle) {
    Complex z = 1, step = std::polar(1., -angle);
    Moment m{};
    for (size_t i = 0; i < s.size(); ++i) {
        m.h += double(s[i])*z;
        m.t += (i*double(s[i]))*z;
        z *= step;
    }
    return m;
}
// For C=Y conj(X), i C' = Ty conj(X) - Y conj(Tx).
// Integrate Re(i C' conj(C)) directly, without division at spectral nulls.
struct Integral { double numerator, weight; };
Integral integrand(Moment x, Moment y) {
    const auto c = y.h*std::conj(x.h);
    return {std::real((y.t*std::conj(x.h)-y.h*std::conj(x.t))*std::conj(c)), std::norm(c)};
}
std::vector<Moment> moments(const Signal& x, size_t n, size_t first, size_t end) {
    Spectrum a(n);
    std::vector<Moment> out(end-first);
    for (size_t i = 0; i < x.size(); ++i) a[i] = x[i];
    fft(a);
    for (size_t k = first; k < end; ++k) out[k-first].h = a[k];
    std::fill(a.begin(), a.end(), 0.);
    for (size_t i = 0; i < x.size(); ++i) a[i] = i*double(x[i]);
    fft(a);
    for (size_t k = first; k < end; ++k) out[k-first].t = a[k];
    return out;
}
}

double computeWeightedCrossSpectrumGroupDelay(const Signal& x, const Signal& y,
        double rate, double low, double high, size_t fftSize) {
    validateSignal(x, rate);
    validateSignal(y, rate);
    const size_t length = std::max(x.size(), y.size());
    if (!fftSize) fftSize = std::bit_ceil(std::max<size_t>(16384, length));
    check(std::has_single_bit(fftSize) && fftSize >= length && fftSize <= 4194304 &&
          low >= 0 && high > low && high <= rate/2, "Invalid group delay grid.");
    auto endpoint = [&](double f) {
        return integrand(atFrequency(x, 2*pi*f/rate), atFrequency(y, 2*pi*f/rate));
    };
    const auto left = endpoint(low), right = endpoint(high);
    // Composite trapezoids with true edge values and partial end intervals.
    // Refine by zero-padding. Two successive stable grids avoid relying on
    // the phase of the first or last FFT bin relative to the band edge.
    double previous = 0;
    int stable = 0;
    for (size_t n = fftSize; ; n *= 2) {
        const size_t first = size_t(std::floor(low*n/rate))+1;
        const size_t end = size_t(std::ceil(high*n/rate));
        const auto a = moments(x, n, first, end), b = moments(y, n, first, end);
        double f0 = low, num = 0, weight = 0;
        auto last = left;
        auto add = [&](double f, Integral value) {
            num += (value.numerator+last.numerator)*(f-f0);
            weight += (value.weight+last.weight)*(f-f0);
            f0 = f;
            last = value;
        };
        for (size_t i = 0; i < a.size(); ++i) add((first+i)*rate/n, integrand(a[i], b[i]));
        add(high, right);
        check(weight > 0, "Silent cross spectrum.");
        const double ms = 1000*num/(rate*weight);
        stable = n > fftSize && std::abs(ms-previous) < .0002 ? stable+1 : 0;
        if ((stable >= 2 && n >= 4*length) || n >= 4194304) return ms;
        previous = ms;
    }
}

EarlySpectrumError measureEarlySpectrumError(const Signal& x, const Signal& y, double direct,
        double rate, double low, double high) {
    validatePair(x, y, direct, rate);
    high = std::min(high, rate/2);
    check(low >= 0 && high > low, "Invalid early spectrum band.");
    const size_t start = size_t(std::ceil(direct)), end = size_t(direct+.004*rate);
    check(end < std::min(x.size(), y.size()), "Incomplete early window.");
    const size_t n = std::bit_ceil(size_t(rate/5));
    Spectrum a(n), b(n);
    for (size_t i = start; i <= end; ++i) {
        const double r = std::clamp(((i-direct)/(.004*rate)-.75)*4, 0., 1.);
        const double w = .5+.5*std::cos(pi*r);
        a[i-start] = w*x[i];
        b[i-start] = w*y[i];
    }
    fft(a); fft(b);
    EarlySpectrumError result;
    int count = 0;
    for (size_t k = size_t(std::ceil(low*n/rate)); k <= high*n/rate; ++k) {
        const double d = db(std::norm(b[k]))-db(std::norm(a[k]));
        result.rmsDb += d*d;
        result.maxAbsDb = std::max(result.maxAbsDb, std::abs(d));
        ++count;
    }
    check(count > 0, "No early spectrum bins.");
    result.rmsDb = std::sqrt(result.rmsDb/count);
    return result;
}

namespace {
struct Peak { double lag, value; };
Peak maximum(const Real& c, int lo, int hi) {
    const int i = int(std::max_element(c.begin()+lo, c.begin()+hi+1)-c.begin());
    double p = 0;
    if (i > lo && i < hi) {
        const double d = 2*c[i]-c[i-1]-c[i+1];
        if (d > 0) p = .5*(c[i+1]-c[i-1])/d;
    }
    return {i+p, c[i]};
}
Real correlation(const Real& left, const Real& right, int radius) {
    Real c(2*radius+1);
    const double scale = std::sqrt(energy(left)*energy(right));
    if (!scale) return c;
    const auto n = std::bit_ceil(left.size()+right.size()+2*radius);
    Spectrum x(n), y(n);
    std::copy(left.begin(), left.end(), x.begin());
    std::copy(right.begin(), right.end(), y.begin());
    fft(x); fft(y);
    for (size_t k = 0; k < n; ++k) x[k] = std::conj(x[k])*y[k];
    fft(x, true);
    for (int i = -radius; i <= radius; ++i)
        c[i+radius] = std::min(1., std::abs(x[(n+i)%n].real())/scale);
    return c;
}
double directLag(const BinauralMimoChannel& x, double rate) {
    std::array<Real, 2> direct;
    const double half = .00035*rate;
    const int width = int(std::ceil(half));
    int offset = 0;
    for (int e = 0; e < 2; ++e) {
        const auto& v = x.ears[e];
        const int center = int(std::round(x.directSamples[e]));
        offset += e ? center : -center;
        direct[e].resize(2*width+1);
        for (int i = -width; i <= width; ++i) {
            const int n = center+i;
            const double t = (n-x.directSamples[e])/half;
            if (n >= 0 && n < int(v.size()) && std::abs(t) < 1)
                direct[e][i+width] = v[n]*(.5+.5*std::cos(pi*t));
        }
        check(energy(direct[e]) > 0, "Silent direct window.");
    }
    const int r = int(.00025*rate);
    return (maximum(correlation(direct[0], direct[1], r), 0, 2*r).lag-r+offset)*1e6/rate;
}
struct Late {
    Real c;
    std::array<double, 2> powers{};
    double itd = 0, iacc = 0, peak = 0;
};
Late lateAnalysis(const BinauralMimoChannel& x, double rate, double low, double high,
                  size_t start, size_t length, int r) {
    Late out;
    std::array<Real, 2> ears;
    for (int e = 0; e < 2; ++e) {
        Real input(x.ears[e].begin(), x.ears[e].end());
        input.resize(length);
        auto v = band(std::move(input), rate, low, high);
        if (start < v.size()) ears[e].assign(v.begin()+start, v.end());
        out.powers[e] = energy(ears[e]);
    }
    out.c = correlation(ears[0], ears[1], r);
    const auto p = maximum(out.c, 0, 2*r);
    out.peak = p.value;
    out.itd = p.value ? (p.lag-r)*1e6/rate : 0;
    const int width = int(.001*rate);
    out.iacc = maximum(out.c, r-width, r+width).value;
    return out;
}
}

DirectItd measureDirectItdUs(const BinauralMimoChannel& x, const BinauralMimoChannel& y,
                             double rate) {
    validate(x, rate); validate(y, rate);
    check(!x.excluded && !y.excluded, "Excluded ITD input.");
    const double a = directLag(x, rate), b = directLag(y, rate);
    return {a, b, b-a};
}

LateLowBandSpatialMetrics measureLateLowBandSpatialMetrics(const BinauralMimoChannel& x,
        const BinauralMimoChannel& y, double rate, double low, double high, double startMs) {
    validate(x, rate); validate(y, rate);
    check(!x.excluded && !y.excluded && startMs >= 0 && startMs <= 10000, "Invalid late input.");
    const size_t start = size_t(std::ceil(std::max(x.directSamples[0], x.directSamples[1])
                                          + rate*startMs/1000));
    // IACC uses +/-1 ms. Inspect +/-10 ms separately for modal lobe switches.
    const int r = int(.010*rate);
    const auto length = std::max({x.ears[0].size(), x.ears[1].size(), y.ears[0].size(), y.ears[1].size()});
    const auto a = lateAnalysis(x, rate, low, high, start, length, r);
    const auto b = lateAnalysis(y, rate, low, high, start, length, r);
    LateLowBandSpatialMetrics out;
    out.itdUs = {a.itd, b.itd, b.itd-a.itd};
    out.iacc = {a.iacc, b.iacc, b.iacc-a.iacc};
    out.ccfPeakBefore = a.peak;
    out.ccfPeakAfter = b.peak;
    const int center = r+int(std::round(a.itd*rate/1e6)), width = int(.001*rate);
    const auto local = maximum(b.c, std::max(0, center-width), std::min(2*r, center+width));
    out.localLagAfterUs = local.value ? (local.lag-r)*1e6/rate : 0;
    out.localPeakAfter = local.value;
    for (int i = 1; i < 2*r; ++i) {
        if (b.c[i] > b.c[i-1] && b.c[i] >= b.c[i+1] &&
            std::abs((i-r)*1e6/rate-b.itd) > 1000 && b.peak > 0)
            out.secondPeakRatioAfter = std::max(out.secondPeakRatioAfter, b.c[i]/b.peak);
    }
    out.lateBandEnergyDeltaDb = db(b.powers[0]+b.powers[1])-db(a.powers[0]+a.powers[1]);
    for (int e = 0; e < 2; ++e)
        out.earEnergyDeltaDb[e] = db(b.powers[e])-db(a.powers[e]);
    out.weakCorrelation = b.peak < .5;
    const bool moved = std::abs(b.itd-a.itd) > 1000;
    const double previousAtNewLag = a.c[r+int(std::round(b.itd*rate/1e6))];
    out.competingLobeHop = moved && out.secondPeakRatioAfter >= .85 &&
        (local.value >= .70*b.peak || previousAtNewLag >= .70*a.peak);
    out.peakHoppingDetected = out.competingLobeHop || (out.weakCorrelation && moved);
    return out;
}

MidbandPreRinging measureMidbandPreRinging(const Signal& x, const Signal& y,
                                          double direct, double rate) {
    validatePair(x, y, direct, rate);
    const size_t n = std::bit_ceil(std::max({size_t(16384), x.size(), y.size()}));
    Spectrum a(n), b(n);
    MidbandPreRinging out;
    for (size_t i = 0; i < direct; ++i) {
        a[i] = x[i]; b[i] = y[i];
        out.maxAbsPreDirectDelta = std::max(out.maxAbsPreDirectDelta, std::abs(a[i]-b[i]));
    }
    // Gate before transforming so post-direct changes cannot contaminate the prefix.
    fft(a); fft(b);
    const size_t lo = size_t(std::ceil(1000*n/rate)), hi = size_t(4000*n/rate);
    double pa = 0, pb = 0;
    for (size_t k = lo; k <= hi; ++k) {
        pa += std::norm(a[k]); pb += std::norm(b[k]);
    }
    out.beforeDb = db(2*pa/n);
    out.afterDb = db(2*pb/n);
    out.deltaDb = out.afterDb-out.beforeDb;
    std::fill(a.begin(), a.end(), 0.);
    std::fill(b.begin(), b.end(), 0.);
    std::copy(x.begin(), x.end(), a.begin());
    std::copy(y.begin(), y.end(), b.begin());
    for (size_t i = 0; i < n; ++i) b[i] -= a[i];
    fft(a); fft(b);
    double reference = 0, leakage = 0;
    for (size_t k = lo; k <= hi; ++k) {
        reference = std::max(reference, std::norm(a[k]));
        leakage = std::max(leakage, std::norm(b[k]));
    }
    out.stopbandLeakageDb = db(leakage/std::max(1e-30, reference));
    return out;
}

BinauralMimoQa evaluateBinauralMimoQa(const std::vector<BinauralMimoChannel>& x,
        const std::vector<BinauralMimoChannel>& y, double rate, double low, double high,
        const std::function<bool()>& cancel) {
    BinauralMimoQa result;
    try {
        check(!x.empty() && x.size() <= 16 && x.size() == y.size(), "Mismatched MIMO sets.");
        std::ostringstream report;
        for (size_t i = 0; i < x.size(); ++i) {
            const auto& a = x[i]; const auto& b = y[i];
            check(a.id == b.id && a.excluded == b.excluded, "Mismatched MIMO channel.");
            if (a.excluded) continue;
            BinauralMimoQaChannel q;
            q.id = a.id;
            for (int e = 0; e < 2; ++e) {
                if (cancel && cancel()) {
                    result.cancelled = true;
                    throw std::runtime_error("MIMO QA cancelled.");
                }
                const auto& left = a.ears[e]; const auto& right = b.ears[e];
                const double d = a.directSamples[e];
                q.lundeby[e] = estimateLundebyCrossover(left, rate, low, high);
                q.early[e] = measureEarlySpectrumError(left, right, d, rate);
                q.earlyFullBand[e] = measureEarlySpectrumError(left, right, d, rate, 20);
                q.midband[e] = measureMidbandPreRinging(left, right, d, rate);
                q.groupDelayChangeMs[e] = computeWeightedCrossSpectrumGroupDelay(left, right, rate, low, high);
            }
            q.directItd = measureDirectItdUs(a, b, rate);
            q.late = measureLateLowBandSpatialMetrics(a, b, rate, low, high);
            report << a.id << " direct ITD change " << q.directItd.deltaUs << " us, late energy "
                   << q.late.lateBandEnergyDeltaDb << " dB, peak hopping "
                   << q.late.peakHoppingDetected << '\n';
            result.channels.push_back(q);
        }
        check(!result.channels.empty(), "No active MIMO channels.");
        result.report = report.str();
    } catch (const std::exception& e) {
        result.channels.clear();
        result.error = e.what();
    }
    return result;
}
}
