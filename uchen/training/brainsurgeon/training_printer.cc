#include "uchen/training/brainsurgeon/training_printer.h"

#include <cmath>
#include <iterator>
#include <valarray>

#include "absl/status/status.h"
#include "absl/strings/str_format.h"

namespace uchen::training::brainsurgeon::internal {

Stats GradientStats(const std::valarray<float>& gradients) {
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

absl::Status ValidateGradients(absl::string_view label, const Stats& stats) {
  if (stats.nans > 0) {
    return absl::Status(
        absl::StatusCode::kOutOfRange,
        absl::StrFormat("%s: gradient collapse, %ld nans", label, stats.nans));
  } else if (stats.infs > 0) {
    return absl::Status(
        absl::StatusCode::kOutOfRange,
        absl::StrFormat("%s: gradient explosion, %ld infs", label, stats.infs));
  }
  return absl::OkStatus();
}

}  // namespace uchen::training::brainsurgeon::internal