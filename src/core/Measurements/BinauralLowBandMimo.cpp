#include "BinauralLowBandMimo.h"
#include "BinauralMimoMetrics.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <span>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace acoustic {
double exactQuadraticPositiveUpperRoot(double a, double b, double c) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || c > 0) return 0;
    if (a == 0) return b > 0 ? -c/b : inf;
    if (c == 0) {
        if (b > 0 || (b == 0 && a > 0)) return 0;
        return a > 0 ? -b/a : inf;
    }
    if (a < 0 && b <= 0) return inf;
    // Substitute x = 2^s y before scaling. A single common exponent can
    // otherwise erase the constant even when the smaller root is normal.
    const int ea = std::ilogb(a), ec = std::ilogb(c);
    const int s = int(std::floor(.5*(ec-ea)));
    const int eb = b == 0 ? -10000 : std::ilogb(b)+s-ec;
    if (eb > 500) return b > 0 ? -c/b : -b/a;
    a = std::scalbn(a, 2*s-ec);
    b = eb < -500 ? 0 : std::scalbn(b, s-ec);
    c = std::scalbn(c, -ec);
    const double d = std::fma(-4*a, c, b*b);
    if (a < 0 && d <= 0) return inf; // Touching a maximum does not leave feasibility.
    const double root = std::sqrt(std::max(0., d));
    return std::scalbn(b >= 0 ? -2*c/(b+root) : (root-b)/(2*a), s);
}

namespace {
using namespace mimo_detail;
using Vec = std::vector<double>;
using Matrix = std::vector<Vec>;
using Settings = BinauralLowBandMimoSettings;
using Channels = std::vector<BinauralMimoChannel>;
using Result = BinauralLowBandMimoResult;
using Cancel = std::function<bool()>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Cancelled : std::runtime_error { Cancelled() : runtime_error("MIMO design cancelled.") {} };
void poll(const Cancel& cancel) { if (cancel && cancel()) throw Cancelled(); }

void validateSettings(const Settings& s, double rate) {
    require(rate >= 8000 && rate <= 192000 && s.lowHz >= 5 && s.highHz > s.lowHz &&
            s.highHz <= 250 && s.earlyProtectMs >= 4 && s.earlyProtectMs <= 100 &&
            s.transitionMs > 0 && s.transitionMs <= 200 && s.targetLateT60Ms > 0 &&
            s.targetLateT60Ms <= 10000 && s.filterLengthMs > 0 && s.filterLengthMs <= 1000 &&
            s.analysisHorizonMs > s.earlyProtectMs && s.analysisHorizonMs <= 3000 &&
            s.regularization > 0 && s.regularization <= 1e6 &&
            s.smoothness >= 0 && s.smoothness <= 1e6 &&
            s.maxRowDriveDb >= 0 && s.maxRowDriveDb <= 60 &&
            s.directCap >= 1 && s.directCap <= 4096 &&
            s.solverMode >= SolverMode::Auto && s.solverMode <= SolverMode::ConjugateGradient,
            "Invalid MIMO rate, band, protection, decay, regularization, drive or solver.");
}
double dot(const Vec& a, const Vec& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}
void add(Vec& a, const Vec& b, double scale) {
    for (size_t i = 0; i < a.size(); ++i) a[i] += scale*b[i];
}
Vec multiply(const Matrix& a, const Vec& x) {
    Vec y(a.front().size());
    for (size_t i = 0; i < a.size(); ++i) add(y, a[i], x[i]);
    return y;
}
Vec transposeMultiply(const Matrix& a, const Vec& y) {
    Vec x(a.size());
    for (size_t i = 0; i < a.size(); ++i) x[i] = dot(a[i], y);
    return x;
}

// Lambda is block pentadiagonal. D2 never spans a speaker boundary.
// Store and factor only its three lower diagonals.
struct Penalty {
    using Band = std::vector<std::array<double, 3>>;
    Band a, l;
    Penalty(int n, int taps, double ridge, double smooth) : a(n) {
        constexpr double d[] = {1, -2, 1};
        for (int i = 0; i < n; ++i) {
            a[i][0] += ridge;
            if (i%taps+2 >= taps) continue;
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k <= j; ++k) a[i+j][j-k] += smooth*d[j]*d[k];
        }
        l = a;
        for (int i = 0; i < n; ++i) {
            if (i >= 2) l[i][2] /= l[i-2][0];
            if (i >= 1) l[i][1] = (l[i][1]-l[i][2]*l[i-1][1])/l[i-1][0];
            l[i][0] = std::sqrt(l[i][0]-l[i][1]*l[i][1]-l[i][2]*l[i][2]);
            require(l[i][0] > 0, "Singular regularization.");
        }
    }
    void accumulate(Vec& y, const Vec& x) const {
        for (size_t i = 0; i < a.size(); ++i) {
            y[i] += a[i][0]*x[i];
            for (size_t d = 1; d <= 2 && d <= i; ++d) {
                y[i] += a[i][d]*x[i-d];
                y[i-d] += a[i][d]*x[i];
            }
        }
    }
    void solve(Vec& x) const {
        for (size_t i = 0; i < l.size(); ++i) {
            for (size_t d = 1; d <= 2 && d <= i; ++d) x[i] -= l[i][d]*x[i-d];
            x[i] /= l[i][0];
        }
        for (size_t i = l.size(); i-- > 0;) {
            x[i] /= l[i][0];
            for (size_t d = 1; d <= 2 && d <= i; ++d) x[i-d] -= l[i][d]*x[i];
        }
    }
};

Vec cholesky(Matrix& a, Vec b, const Cancel& cancel) {
    for (size_t i = 0; i < a.size(); ++i) {
        poll(cancel);
        for (size_t j = 0; j <= i; ++j) {
            const double v = a[i][j]-std::inner_product(a[i].begin(), a[i].begin()+j,
                                                        a[j].begin(), 0.);
            if (i == j) {
                require(v > 0, "MIMO normal matrix is not positive definite.");
                a[i][j] = std::sqrt(v);
            } else a[i][j] = v/a[j][j];
        }
        b[i] = (b[i]-std::inner_product(a[i].begin(), a[i].begin()+i, b.begin(), 0.))/a[i][i];
    }
    for (size_t i = b.size(); i-- > 0;) {
        b[i] /= a[i][i];
        for (size_t j = 0; j < i; ++j) b[j] -= a[i][j]*b[i];
    }
    return b;
}

// A and r already include sqrt(W). The dual identity below avoids the
// subtractive cancellation of two large Lambda^-1 terms.
Vec woodbury(const Matrix& a, Vec r, const Penalty& penalty, const Cancel& cancel) {
    Matrix gram(r.size(), Vec(r.size()));
    for (size_t i = 0; i < r.size(); ++i) {
        poll(cancel);
        Vec row(a.size());
        for (size_t j = 0; j < a.size(); ++j) row[j] = a[j][i];
        penalty.solve(row);
        gram[i][i] = 1;
        for (size_t j = 0; j < a.size(); ++j)
            for (size_t k = 0; k <= i; ++k) gram[i][k] += row[j]*a[j][k];
        r[i] = -r[i];
    }
    auto x = transposeMultiply(a, cholesky(gram, r, cancel));
    penalty.solve(x);
    return x;
}

Vec solve(const Matrix& a, const Vec& r, int taps, const Settings& s, BinauralMimoFit& fit,
          const Cancel& cancel) {
    const int m = fit.rows = int(r.size()), n = fit.columns = int(a.size());
    fit.solverUsed = s.solverMode;
    if (s.solverMode == SolverMode::Auto)
        fit.solverUsed = std::min(m, n) > s.directCap ? SolverMode::ConjugateGradient :
                         n <= m ? SolverMode::Cholesky : SolverMode::Woodbury;
    Vec diagonal(n);
    for (int i = 0; i < n; ++i) diagonal[i] = dot(a[i], a[i]);
    const double scale = std::accumulate(diagonal.begin(), diagonal.end(), 0.)/
                         std::max<std::ptrdiff_t>(1, std::count_if(diagonal.begin(), diagonal.end(),
                                                   [](double v){ return v > 0; }));
    Vec x(n), b = transposeMultiply(a, r);
    for (auto& v : b) v = -v;
    fit.constant = dot(r, r);
    const double b2 = dot(b, b);
    if (!b2) return x;
    fit.regularizationLambda = s.regularization*scale;
    Penalty penalty(n, taps, fit.regularizationLambda, s.smoothness*scale);
    auto normal = [&](const Vec& v) {
        auto y = transposeMultiply(a, multiply(a, v));
        penalty.accumulate(y, v);
        return y;
    };
    auto residual = [&]() {
        auto v = b;
        add(v, normal(x), -1);
        return v;
    };
    if (fit.solverUsed == SolverMode::Cholesky) {
        require(n <= 4096, "Forced primal matrix exceeds direct memory budget.");
        Matrix gram(n, Vec(n));
        for (int i = 0; i < n; ++i) {
            poll(cancel);
            for (int j = 0; j <= i; ++j)
                gram[i][j] = dot(a[i], a[j]) + (i-j <= 2 ? penalty.a[i][i-j] : 0.);
        }
        x = cholesky(gram, b, cancel);
    } else if (fit.solverUsed == SolverMode::Woodbury) {
        require(m <= 4096, "Forced dual matrix exceeds direct memory budget.");
        x = woodbury(a, r, penalty, cancel);
    } else {
        for (int i = 0; i < n; ++i) diagonal[i] += penalty.a[i][0];
        Vec v = b, direction(n);
        double previous = 0;
        for (int it = 1; it <= 4*n+64; ++it) {
            poll(cancel);
            Vec z(n);
            for (int i = 0; i < n; ++i) z[i] = v[i]/diagonal[i];
            const double rho = dot(v, z), beta = previous ? rho/previous : 0;
            for (int i = 0; i < n; ++i) direction[i] = z[i]+beta*direction[i];
            auto prod = normal(direction);
            const double step = rho/dot(direction, prod);
            add(x, direction, step);
            add(v, prod, -step);
            previous = rho;
            fit.cgIterations = it;
            if (dot(v, v) <= 1e-22*b2) {
                v = residual(); // Test the true residual, not just the recurrence.
                if (dot(v, v) <= 1e-20*b2) break;
                previous = 0;
            }
        }
    }
    auto v = residual();
    fit.relativeResidual = std::sqrt(dot(v, v)/b2);
    require(fit.relativeResidual <= (fit.cgIterations ? 1e-10 : 1e-7), "MIMO solve did not converge.");
    const auto y = multiply(a, x);
    fit.linear = 2*dot(r, y);
    fit.quadratic = dot(y, y);
    // Convex J: bounding the slope at one proves monotonicity on [0,1].
    require(fit.linear+2*fit.quadratic <= 1e-10*fit.constant, "Non-monotone MIMO residual.");
    return x;
}

struct Source {
    std::array<int, 2> onset{}, end{};
    std::array<bool, 2> converged{};
    std::array<Vec, 2> filtered, column;
};
struct Train {
    int shift = 1; // Strictly proper even if the support arrives much later.
    Vec x;
};
using Trains = std::vector<std::vector<Train>>;

Source prepare(const BinauralMimoChannel& c, double rate, const Settings& s) {
    Source src;
    for (int e = 0; e < 2; ++e) {
        const auto& v = c.ears[e];
        // No threshold: even background or quantisation preceding the peak
        // counts as causal support. Absolute times are never re-zeroed.
        src.onset[e] = int(std::find_if(v.begin(), v.end(), [](float x){ return x != 0; })-v.begin());
        auto estimate = estimateLundebyCrossover(v, rate, s.lowHz, s.highHz);
        const double horizon = c.directSamples[e]+rate*s.analysisHorizonMs/1000;
        double end = std::min(horizon, estimate.observedSupportSeconds*rate);
        src.converged[e] = estimate.converged;
        if (estimate.converged) end = std::min(end, estimate.crossoverSeconds*rate);
        src.end[e] = int(std::floor(end));
    }
    return src;
}

void fitPrimary(size_t p, const Channels& channels, const std::vector<Source>& sources,
                const std::vector<size_t>& active, Trains& trains, Result& out,
                double rate, const Settings& s, const Cancel& cancel) {
    const int stride = out.stride;
    const int taps = int(std::ceil(s.filterLengthMs*rate/(1000*stride)));
    auto& fit = out.fits[p];
    std::array<double, 2> protectedEnd;
    for (int e = 0; e < 2; ++e) {
        protectedEnd[e] = channels[p].directSamples[e]+rate*s.earlyProtectMs/1000;
        fit.analysisEndSeconds[e] = sources[p].end[e]/rate;
        fit.lundebyConverged[e] = sources[p].converged[e];
    }
    for (auto j : active) {
        auto& t = trains[j][p];
        for (int e = 0; e < 2; ++e)
            t.shift = std::max(t.shift, int(std::floor(protectedEnd[e]))+1-sources[j].onset[e]);
    }
    // Finite quadrature on the shift lattice. Each row is an exact full-rate
    // sample (including the final fractional cell), not a resampled IR.
    struct Row { int ear, time; double weight; };
    std::vector<Row> rows;
    Vec r;
    for (int e = 0; e < 2; ++e) {
        const int end = sources[p].end[e];
        for (int start = int(protectedEnd[e])+1; start < end; start += stride) {
            const int width = std::min(stride, end-start), time = start+width/2;
            const double ms = (time-protectedEnd[e])*1000/rate;
            // Give late samples full weight, while retaining a nonzero cost
            // on the first reflections during the handover to the late field.
            const double w = std::sqrt(double(width)/stride)*(.2+.8*std::min(ms/80., 1.));
            const double blend = .5-.5*std::cos(std::numbers::pi*std::min(1., ms/s.transitionMs));
            const double loss = -std::expm1(-std::log(1000.)*ms/s.targetLateT60Ms);
            rows.push_back({e, time, w});
            r.push_back(w*blend*loss*sources[p].filtered[e][time]);
        }
    }
    if (r.empty()) return;
    require(active.size()*taps*rows.size() <= 64000000, "MIMO design matrix exceeds memory budget.");
    Matrix a(active.size()*taps, Vec(rows.size()));
    for (size_t j = 0; j < active.size(); ++j) {
        poll(cancel);
        const size_t index = active[j];
        const auto& source = sources[index];
        const int shift = trains[index][p].shift;
        for (int k = 0; k < taps; ++k) {
            auto& column = a[j*taps+k];
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto [ear, time, w] = rows[i];
                const int n = time-shift-k*stride;
                if (n >= 0 && n < int(source.column[ear].size()))
                    column[i] = w*source.column[ear][n];
            }
        }
    }
    auto x = solve(a, r, taps, s, fit, cancel);
    for (size_t j = 0; j < active.size(); ++j)
        trains[active[j]][p].x.assign(x.begin()+j*taps, x.begin()+(j+1)*taps);
    out.cgIterations = std::max(out.cgIterations, fit.cgIterations);
    out.regularizationLambda = std::max(out.regularizationLambda, fit.regularizationLambda);
}

struct Drive {
    std::complex<double> self{}, sum{};
    double others = 0, power = 0;
    double bound(double g) const {
        const double c = (1-g)*(1+g), u = self.real();
        return std::min({1., others > 0 ? g/others : 1.,
            exactQuadraticPositiveUpperRoot(std::norm(self)-others*others, 2*(u+g*others), c),
            exactQuadraticPositiveUpperRoot(std::norm(sum), 2*sum.real(), c),
            exactQuadraticPositiveUpperRoot(power, 2*u, c)});
    }
};

using Complex = std::complex<double>;
using View = std::span<const Complex>;
constexpr double pi = std::numbers::pi;

Complex determinant(std::array<Complex, 256>& a, size_t m) {
    Complex det = 1;
    for (size_t k = 0; k < m; ++k) {
        size_t pivot = k;
        for (size_t j = k+1; j < m; ++j)
            if (std::norm(a[j*m+k]) > std::norm(a[pivot*m+k])) pivot = j;
        if (a[pivot*m+k] == Complex{}) return 0;
        if (pivot != k) {
            for (size_t j = k; j < m; ++j) std::swap(a[k*m+j], a[pivot*m+j]);
            det = -det;
        }
        det *= a[k*m+k];
        for (size_t j = k+1; j < m; ++j) {
            const auto ratio = a[j*m+k]/a[k*m+k];
            for (size_t l = k+1; l < m; ++l) a[j*m+l] -= ratio*a[k*m+l];
        }
    }
    return det;
}

// The Fourier polynomial on [u,v] differs from its chord by at most
// (v-u)^2/8 * sup |F''|, with sup |F''| <= sum n^2 |f[n]|.
// This second-derivative bound contracts by four on each subdivision.
// All bounds use the actual finite, full-rate taps returned to the caller.
struct Certificate {
    const std::vector<size_t>& active;
    Result& out;
    const Cancel& cancel;
    const size_t m, n;
    const double step;
    Spectrum grid;
    std::array<double, 16> curvature{};
    std::map<double, Spectrum> extra;
    double guard = 1e-11;

    Certificate(const std::vector<size_t>& indices, Result& result, const Cancel& stop)
        : active(indices), out(result), cancel(stop), m(active.size()), n(out.driveFftSize),
          step(2*pi/n), grid((n/2+1)*m*m) {
        for (size_t j = 0; j < m; ++j) {
            double norm = 0;
            for (size_t p = 0; p < m; ++p) {
                poll(cancel);
                const auto& f = out.deltaFilters[active[j]][active[p]];
                if (f.empty()) continue;
                Spectrum z(n);
                for (size_t k = 0; k < f.size(); ++k) {
                    z[k] = f[k];
                    norm += std::abs(f[k]);
                    curvature[j] += std::abs(f[k])*(k*step)*(k*step)/8;
                }
                fft(z);
                for (size_t k = 0; k <= n/2; ++k) grid[(k*m+j)*m+p] = z[k];
            }
            guard = std::max(guard, 1e-11*(1+norm));
            curvature[j] *= 1+1e-9;
        }
    }

    View bin(size_t k) const { return {grid.data()+k*m*m, m*m}; }
    View midpoint(double k) {
        auto [it, inserted] = extra.try_emplace(k);
        auto& values = it->second;
        if (inserted) {
            poll(cancel);
            const Complex w = std::polar(1., -step*k);
            for (auto j : active) for (auto p : active) {
                const auto& f = out.deltaFilters[j][p];
                Complex z = 0;
                for (size_t i = f.size(); i-- > 0;) z = z*w+f[i];
                values.push_back(z);
            }
        }
        return values;
    }
    Drive row(View z, size_t j) const {
        Drive d;
        for (size_t p = 0; p < m; ++p) {
            const auto v = z[j*m+p];
            d.sum += v;
            d.power += std::norm(v);
            if (p == j) d.self = v;
            else d.others += std::abs(v);
        }
        return d;
    }

    // Convexity bounds the row L1 norm on the chord by its larger endpoint.
    // Its interpolation error can be charged as one extra off-diagonal drive.
    // L1 also dominates both equal phase and RSS, including between bins.
    void refineDrive(double k, double width, View left, View right, size_t j, double g) {
        auto a = row(left, j), b = row(right, j);
        const double error = curvature[j]*width*width;
        auto& alpha = out.analyticAlphaBound;
        const auto upper = [&](const Drive& d) {
            return std::abs(1.+alpha*d.self)+alpha*(d.others+error);
        };
        if (std::max(upper(a), upper(b)) <= g) return;
        if (alpha*error < 1e-8) {
            a.others += error;
            b.others += error;
            alpha = std::min({alpha, a.bound(g), b.bound(g)});
            return;
        }
        const double half = width/2;
        const auto mid = midpoint(k+half);
        alpha = std::min(alpha, row(mid, j).bound(g));
        refineDrive(k, half, left, mid, j, g);
        refineDrive(k+half, half, mid, right, j, g);
    }
    void limitDrive(double gain) {
        auto& alpha = out.analyticAlphaBound;
        if (gain <= 1+guard) { alpha = 0; return; }
        const double g = gain-guard;
        for (size_t k = 0; k <= n/2; ++k) {
            if (!(k%4096)) poll(cancel);
            for (size_t j = 0; j < m; ++j) alpha = std::min(alpha, row(bin(k), j).bound(g));
        }
        for (size_t k = 0; k < n/2; ++k)
            for (size_t j = 0; j < m; ++j) refineDrive(k, 1, bin(k), bin(k+1), j, g);
    }

    // Last entry is the determinant. For a real causal matrix, the other
    // half circle is its conjugate, so winding = half-circle phase / pi.
    using Values = std::array<Complex, 17>;
    struct Phase {
        double alpha, diagonal = 1, det = 1;
        std::array<double, 17> angle{};
    };
    Values evaluate(View z, double alpha) const {
        Values values{};
        std::array<Complex, 256> a;
        for (size_t i = 0; i < m*m; ++i) a[i] = alpha*z[i];
        for (size_t j = 0; j < m; ++j) values[j] = (a[j*m+j] += 1.);
        values[m] = determinant(a, m);
        return values;
    }

    // Hadamard + multilinearity. Interpolating the matrix instead of its
    // rows' true paths costs at most prod(R+E)-prod(R) in determinant.
    // For the interpolated matrix the second derivative replaces two rows
    // by their endpoint differences. Track the degree-two coefficient of
    // prod(R_i+t*D_i) so its chord error is bounded by coefficient/4.
    double detError(View a, View b, double alpha, double width) const {
        double base = 1, inflated = 1, first = 0, second = 0;
        for (size_t j = 0; j < m; ++j) {
            double l = 0, r = 0, diff = 0;
            for (size_t p = 0; p < m; ++p) {
                const double id = j == p ? 1 : 0;
                const auto u = id+alpha*a[j*m+p], v = id+alpha*b[j*m+p];
                l += std::norm(u); r += std::norm(v); diff += std::norm(u-v);
            }
            const double radius = std::sqrt(std::max(l, r)), d = std::sqrt(diff);
            second = second*radius+first*d;
            first = first*radius+base*d;
            base *= radius;
            inflated *= radius+alpha*curvature[j]*width*width+guard;
        }
        return inflated-base+second/4+guard;
    }

    bool interval(Phase& state, double k, double width, View a, View b,
                  const Values& left, const Values& right) {
        double diagonal = 1, det = 1;
        for (size_t j = 0; j <= m; ++j) {
            const auto u = left[j], v = right[j], d = v-u;
            if (std::min(std::abs(u), std::abs(v)) < .05) return false;
            const double t = d == Complex{} ? 0 :
                std::clamp(-std::real(u*std::conj(d))/std::norm(d), 0., 1.);
            const double distance = std::abs(u+t*d);
            const double error = j == m ? detError(a, b, state.alpha, width) :
                                 state.alpha*curvature[j]*width*width+guard;
            // The whole path lies in a nonzero convex tube around the
            // chord. Its phase increment is therefore the principal one.
            if (distance-error < .05 || std::real(v*std::conj(u)) <= 0) {
                if (width < 1e-8) return false;
                const double half = width/2;
                const auto z = midpoint(k+half);
                const auto mid = evaluate(z, state.alpha);
                return interval(state, k, half, a, z, left, mid) &&
                       interval(state, k+half, half, z, b, mid, right);
            }
            double& minimum = j == m ? det : diagonal;
            minimum = std::min(minimum, distance-error);
        }
        state.diagonal = std::min(state.diagonal, diagonal);
        state.det = std::min(state.det, det);
        for (size_t j = 0; j <= m; ++j)
            state.angle[j] += std::arg(right[j]*std::conj(left[j]));
        return true;
    }

    bool minimumPhase(double alpha) {
        poll(cancel);
        Phase phase{alpha};
        auto left = evaluate(bin(0), alpha);
        for (size_t k = 0; k < n/2; ++k) {
            if (!(k%4096)) poll(cancel);
            auto right = evaluate(bin(k+1), alpha);
            if (!interval(phase, k, 1, bin(k), bin(k+1), left, right)) return false;
            left = right;
        }
        for (size_t j = 0; j <= m; ++j)
            if (std::abs(phase.angle[j]/pi) > 1e-6) return false;
        out.minDiagonalModulus = phase.diagonal;
        out.minDeterminantModulus = phase.det;
        return true;
    }

    void apply(double gain) {
        limitDrive(gain);
        out.clampedByHeadroom = out.analyticAlphaBound < 1;
        double alpha = out.analyticAlphaBound;
        if (alpha > 0 && !minimumPhase(alpha)) {
            out.clampedByMinimumPhase = true;
            double lo = 0, hi = alpha;
            // A diagonal moving towards the negative real axis can enter
            // the exclusion disk. Solve for the first crossing without a
            // subtractive root, then certify the whole matrix at each step.
            for (size_t k = 0; k <= n/2; ++k) for (size_t j = 0; j < m; ++j) {
                const auto z = bin(k)[j*m+j];
                if (z.real() >= 0) continue;
                const double c = 1-.05*.05, disc = z.real()*z.real()-c*std::norm(z);
                if (disc > 0) hi = std::min(hi, c/(-z.real()+std::sqrt(disc)));
            }
            while (hi-lo > 1e-12) {
                const double mid = (lo+hi)/2;
                if (minimumPhase(mid)) lo = mid;
                else hi = mid;
            }
            alpha = lo;
        }
        out.appliedAlpha = alpha;
        double coherent = 1, equal = 1, rss = 1;
        auto measure = [&](View z) {
            for (size_t j = 0; j < m; ++j) {
                const auto v = row(z, j);
                coherent = std::max(coherent, std::abs(1.+alpha*v.self)+alpha*v.others);
                equal = std::max(equal, std::abs(1.+alpha*v.sum));
                rss = std::max(rss, 1+2*alpha*v.self.real()+alpha*alpha*v.power);
            }
        };
        for (size_t k = 0; k <= n/2; ++k) measure(bin(k));
        for (const auto& entry : extra) measure(entry.second);
        out.maxCoherentRowDriveDb = 20*std::log10(coherent);
        out.maxEqualPhaseRowDriveDb = 20*std::log10(equal);
        out.maxRssRowDriveDb = 10*std::log10(rss);
        require(std::max({coherent, equal, std::sqrt(rss)}) <= gain, "MIMO drive bound failed.");
        for (auto& row : out.deltaFilters) for (auto& f : row) {
            if (!alpha) f.clear();
            else for (auto& v : f) v *= alpha;
        }
    }
};

void makeFilters(const Trains& trains, const std::vector<size_t>& active, Result& out,
                 double rate, const Settings& s, const Cancel& cancel) {
    // Truncate only the numerically exhausted IIR tail, well after the last tap.
    const size_t length = size_t(std::ceil(rate*std::max(5/s.lowHz, 32/s.highHz)));
    std::vector<float> impulse(length);
    impulse[0] = 1;
    auto kernel = band(impulse, rate, s.lowHz, s.highHz);
    size_t longest = 0;
    for (auto j : active) for (auto p : active) {
        const auto& t = trains[j][p];
        if (!t.x.empty())
            longest = std::max(longest, t.shift+(t.x.size()-1)*out.stride+kernel.size());
    }
    if (!longest) return;
    require(longest*active.size()*active.size() <= 64000000, "MIMO filter budget exceeded.");
    const size_t n = std::bit_ceil(std::max<size_t>(65536, 8*longest));
    require((n/2+1)*active.size()*active.size() <= 150000000, "MIMO grid budget exceeded.");
    out.driveFftSize = int(n);
    for (auto j : active) for (auto p : active) {
        poll(cancel);
        const auto& t = trains[j][p];
        if (std::none_of(t.x.begin(), t.x.end(), [](double x){ return x != 0; })) continue;
        auto& f = out.deltaFilters[j][p];
        f.resize(t.shift+(t.x.size()-1)*out.stride+kernel.size());
        for (size_t k = 0; k < t.x.size(); ++k) {
            const size_t start = t.shift+k*out.stride;
            for (size_t i = 0; i < kernel.size(); ++i) f[start+i] += t.x[k]*kernel[i];
        }
    }
    Certificate(active, out, cancel).apply(std::pow(10., s.maxRowDriveDb/20));
}

void reconstruct(const Channels& channels, const std::vector<size_t>& active, Result& out,
                 double rate, const Settings& s, const Cancel& cancel) {
    for (auto p : active) for (int e = 0; e < 2; ++e) {
        if (std::none_of(active.begin(), active.end(),
                         [&](size_t j){ return !out.deltaFilters[j][p].empty(); })) continue;
        auto& y = out.responses[p].ears[e];
        size_t count = y.size();
        for (auto j : active) {
            const auto& f = out.deltaFilters[j][p];
            if (!f.empty()) count = std::max(count, channels[j].ears[e].size()+f.size()-1);
        }
        const size_t n = std::bit_ceil(count);
        Spectrum sum(n);
        for (auto j : active) {
            poll(cancel);
            const auto& f = out.deltaFilters[j][p];
            if (f.empty()) continue;
            Spectrum h(n), d(n);
            const auto& v = channels[j].ears[e];
            std::copy(v.begin(), v.end(), h.begin());
            std::copy(f.begin(), f.end(), d.begin());
            fft(h); fft(d);
            for (size_t k = 0; k < n; ++k) sum[k] += h[k]*d[k];
        }
        fft(sum, true);
        y.resize(count);
        // The convolution is identically zero here by construction. Skip
        // only FFT roundoff in the protected prefix, preserving input bits.
        const size_t begin = size_t(channels[p].directSamples[e]+rate*s.earlyProtectMs/1000)+1;
        for (size_t i = begin; i < count; ++i) {
            const double value = y[i]+sum[i].real();
            require(std::isfinite(value) && std::abs(value) <= std::numeric_limits<float>::max(),
                    "Non-finite MIMO reconstruction.");
            y[i] = float(value);
        }
    }
}
}

Result designBinauralLowBandMimo(const Channels& channels, double rate, const Settings& s,
                                 const Cancel& cancel) {
    Result out;
    try {
        poll(cancel);
        validateSettings(s, rate);
        require(!channels.empty() && channels.size() <= 16, "MIMO requires 1..16 loudspeakers.");
        const size_t count = channels.size();
        std::vector<size_t> active;
        std::vector<Source> sources(count);
        for (size_t j = 0; j < count; ++j) {
            poll(cancel);
            validate(channels[j], rate);
            for (const auto& ear : channels[j].ears)
                require(ear.size() >= 64 && ear.size() <= 524288, "Invalid MIMO input length.");
            if (channels[j].excluded) continue;
            active.push_back(j);
            sources[j] = prepare(channels[j], rate, s);
        }
        require(!active.empty(), "All MIMO speakers excluded.");
        for (int e = 0; e < 2; ++e) {
            int end = 0;
            for (auto p : active) end = std::max(end, sources[p].end[e]);
            for (auto j : active) {
                // A shorter source still has causal filter state at later
                // primary rows. Zero-extend the input, not the filtered IR.
                auto v = channels[j].ears[e];
                v.resize(end);
                sources[j].filtered[e] = band(v, rate, s.lowHz, s.highHz);
                // Analyze both paths through the same causal band. Only the
                // synthesized contribution additionally carries the drive filter.
                sources[j].column[e] = band(sources[j].filtered[e], rate, s.lowHz, s.highHz);
            }
        }
        out.stride = int(std::floor(rate/std::max(1500., 6*s.highHz)));
        out.responses = channels;
        out.deltaFilters.assign(count, Matrix(count));
        out.fits.resize(count);
        Trains trains(count, std::vector<Train>(count));
        for (auto p : active) {
            fitPrimary(p, channels, sources, active, trains, out, rate, s, cancel);
            const auto mode = out.fits[p].solverUsed;
            if (p == active.front()) out.solverUsed = mode;
            else if (mode != out.solverUsed) out.solverUsed = SolverMode::Auto;
        }
        makeFilters(trains, active, out, rate, s, cancel);
        reconstruct(channels, active, out, rate, s, cancel);
        std::ostringstream report;
        report << "Direct binaural 2 x " << active.size() << ", " << s.lowHz << ".." << s.highHz
               << " Hz, stride " << out.stride << ", zero bulk delay, alpha " << out.appliedAlpha
               << ", peak coherent/RSS " << out.maxCoherentRowDriveDb << "/"
               << out.maxRssRowDriveDb << " dB.";
        out.report = report.str();
    } catch (const std::exception& e) {
        out = {};
        out.cancelled = dynamic_cast<const Cancelled*>(&e) != nullptr;
        out.error = e.what();
    }
    return out;
}
}
