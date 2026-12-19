#pragma once
#include "BinauralLowBandMimo.h"
#include <complex>
#include <cstddef>

namespace acoustic {
struct LundebyCrossover {
    bool converged = false;
    int iterations = 0;
    double crossoverSeconds = 0, observedSupportSeconds = 0, fileSeconds = 0;
    double noiseFloorDb = -300, slopeDbPerSec = 0, estimatedT60Seconds = 0;
};

struct EarlySpectrumError { double rmsDb = 0, maxAbsDb = 0; };
struct DirectItd { double beforeUs = 0, afterUs = 0, deltaUs = 0; };
struct MimoChange { double before = 0, after = 0, delta = 0; };
struct LateLowBandSpatialMetrics {
    MimoChange itdUs, iacc;
    double ccfPeakBefore = 0, ccfPeakAfter = 0, secondPeakRatioAfter = 0;
    double localLagAfterUs = 0, localPeakAfter = 0, lateBandEnergyDeltaDb = 0;
    std::array<double, 2> earEnergyDeltaDb{};
    bool weakCorrelation = false, competingLobeHop = false, peakHoppingDetected = false;
};
struct MidbandPreRinging {
    // Gate pre-direct energy before spectral analysis. Leakage is the peak
    // correction / peak original spectrum in the same 1..4 kHz band.
    double beforeDb = -300, afterDb = -300, deltaDb = 0;
    double maxAbsPreDirectDelta = 0, stopbandLeakageDb = -300;
};
struct BinauralMimoQaChannel {
    std::string id;
    std::array<LundebyCrossover, 2> lundeby;
    std::array<double, 2> groupDelayChangeMs{};
    std::array<EarlySpectrumError, 2> early, earlyFullBand;
    DirectItd directItd;
    LateLowBandSpatialMetrics late;
    std::array<MidbandPreRinging, 2> midband;
};
struct BinauralMimoQa {
    std::vector<BinauralMimoQaChannel> channels;
    std::string report, error;
    bool cancelled = false;
    explicit operator bool() const { return !cancelled && error.empty() && !channels.empty(); }
};

// Times relative to file origin. Zero cutoffs disable the respective stages.
// Scalar measurement functions throw std::invalid_argument for invalid input.
LundebyCrossover estimateLundebyCrossover(const std::vector<float>& ir,
    double sampleRate = 48000, double lowHz = 0, double highHz = 0);

// Milliseconds, positive when the second signal lags. Weight = |Y conj(X)|^2.
// fftSize sets the base grid. Fractional sub-bins refine the integral.
double computeWeightedCrossSpectrumGroupDelay(const std::vector<float>& reference,
    const std::vector<float>& signal, double sampleRate = 48000, double lowHz = 20,
    double highHz = 150, std::size_t fftSize = 0);
EarlySpectrumError measureEarlySpectrumError(const std::vector<float>& before,
    const std::vector<float>& after, double directSample, double sampleRate = 48000,
    double lowHz = 250, double highHz = 16000);
DirectItd measureDirectItdUs(const BinauralMimoChannel& before,
    const BinauralMimoChannel& after, double sampleRate = 48000);
LateLowBandSpatialMetrics measureLateLowBandSpatialMetrics(
    const BinauralMimoChannel& before, const BinauralMimoChannel& after,
    double sampleRate = 48000, double lowHz = 20, double highHz = 150,
    double lateStartMs = 80);
MidbandPreRinging measureMidbandPreRinging(const std::vector<float>& before,
    const std::vector<float>& after, double directSample, double sampleRate = 48000);
BinauralMimoQa evaluateBinauralMimoQa(const std::vector<BinauralMimoChannel>& before,
    const std::vector<BinauralMimoChannel>& after, double sampleRate = 48000,
    double lowHz = 20, double highHz = 150, const std::function<bool()>& cancel = {});

namespace mimo_detail {
using Spectrum = std::vector<std::complex<double>>;
void fft(Spectrum& data, bool inverse = false);
std::vector<double> band(const std::vector<float>&, double rate, double low, double high);
std::vector<double> band(std::vector<double>, double rate, double low, double high);
void validate(const BinauralMimoChannel&, double rate);
}
}
