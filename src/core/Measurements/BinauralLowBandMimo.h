#pragma once
#include <array>
#include <functional>
#include <string>
#include <vector>

namespace acoustic {
struct BinauralMimoChannel {
    std::string id;
    std::array<std::vector<float>, 2> ears;
    std::array<double, 2> directSamples{}; // Absolute, possibly fractional, same clock.
    bool excluded = false;
};

enum class SolverMode { Auto, Cholesky, Woodbury, ConjugateGradient };

struct BinauralLowBandMimoSettings {
    double lowHz = 20, highHz = 150;
    double earlyProtectMs = 4, transitionMs = 12, targetLateT60Ms = 180;
    // Length of the coefficient train. The causal IIR rings out afterwards.
    double filterLengthMs = 300, analysisHorizonMs = 600;
    // Both multiply the mean active column energy, independently per primary.
    double regularization = 5, smoothness = .002;
    double maxRowDriveDb = 6;
    SolverMode solverMode = SolverMode::Auto;
    int directCap = 768;
};

struct BinauralMimoFit {
    SolverMode solverUsed = SolverMode::Auto;
    int cgIterations = 0, rows = 0, columns = 0;
    double regularizationLambda = 0, relativeResidual = 0;
    std::array<double, 2> analysisEndSeconds{};
    // Without a reliable regression only the observed support and horizon apply.
    std::array<bool, 2> lundebyConverged{};
    // Weighted data error J(a) = constant + linear*a + quadratic*a*a (before cap).
    double constant = 0, linear = 0, quadratic = 0;
};

struct BinauralLowBandMimoResult {
    std::vector<BinauralMimoChannel> responses; // Full linear support, no recentering.
    // Applied correction only [drive][primary], excluding the identity path.
    std::vector<std::vector<std::vector<double>>> deltaFilters;
    std::vector<BinauralMimoFit> fits;
    int addedDelaySamples = 0, stride = 0, driveFftSize = 0, cgIterations = 0;
    double appliedAlpha = 1, analyticAlphaBound = 1;
    double maxCoherentRowDriveDb = 0, maxEqualPhaseRowDriveDb = 0, maxRssRowDriveDb = 0;
    double regularizationLambda = 0; // Largest lambda0 across primaries.
    SolverMode solverUsed = SolverMode::Auto; // Auto if mixed. See fits for each primary.
    // Certified lower bounds over the entire unit circle.
    double minDiagonalModulus = 1, minDeterminantModulus = 1;
    bool clampedByHeadroom = false, clampedByMinimumPhase = false, cancelled = false;
    std::string report, error;
    explicit operator bool() const { return !cancelled && error.empty() && !responses.empty(); }
};

// End of the feasible interval containing zero for a*x^2+b*x+c <= 0.
// Returns infinity if unbounded and 0 if the origin is infeasible.
double exactQuadraticPositiveUpperRoot(double a, double b, double c);

// Offline only. The identity path always retains both measured ears.
BinauralLowBandMimoResult designBinauralLowBandMimo(
    const std::vector<BinauralMimoChannel>& channels, double sampleRate = 48000,
    const BinauralLowBandMimoSettings& settings = {},
    const std::function<bool()>& cancel = {});
}
