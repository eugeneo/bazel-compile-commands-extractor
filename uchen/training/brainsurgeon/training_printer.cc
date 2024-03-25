#include "uchen/training/brainsurgeon/training_printer.h"

#include <cmath>
#include <iterator>
#include <valarray>

namespace uchen::training::brainsurgeon::internal {

namespace {
struct Stats {
  float min;
  float max;
  size_t nans;
  size_t infs;
  size_t zeros;
  size_t count;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Stats& stats) {
    if (stats.count == 0) {
      sink.Append("empty");
    } else if (stats.nans > 0 | stats.infs > 0) {
      sink.Append(absl::StrFormat("%ld items, %ld nans, %ld infs", stats.count,
                                  stats.nans, stats.infs));
    } else {
      sink.Append(
          absl::StrFormat("len: %ld, min: %2.2f, max: %2.2f, zeroes: %ld",
                          stats.count, stats.min, stats.max, stats.zeros));
    }
  }
};

Stats ComputeStats(const std::valarray<float>& gradients) {
  if (gradients.size() == 0) {
    return {.count = 0};
  }
  Stats stats = {};
  stats.count = gradients.size();
  if (stats.count > 0) {
    stats.min = gradients.min();
    stats.max = gradients.max();
  }
  for (auto it = std::begin(gradients); it != std::end(gradients); it++) {
    float f = *it;
    if (std::isnan(f)) {
      stats.nans += 1;
    } else if (std::isinf(f)) {
      stats.infs += 1;
    } else if (f == 0) {
      stats.zeros += 1;
    }
  }
  return stats;
}

}  // namespace

std::string GradientStats(const std::valarray<float>& gradients) {
  return absl::StrCat(ComputeStats(gradients));
}

}  // namespace uchen::training::brainsurgeon::internal