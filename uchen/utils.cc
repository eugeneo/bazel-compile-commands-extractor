#include "uchen/utils.h"

#include <random>
#include <vector>

#include "absl/debugging/stacktrace.h"
#include "absl/debugging/symbolize.h"
#include "absl/log/globals.h"
#include "absl/log/log.h"

namespace uchen::utils {

std::vector<size_t> ShuffledIndexes(size_t max) {
  std::vector<size_t> sample(max);
  for (size_t i = 0; i < sample.size(); ++i) {
    sample[i] = i;
  }
  std::random_device rd;
  std::mt19937 g(rd());
  std::shuffle(sample.begin(), sample.end(), g);
  return sample;
}

void PrintFrames(size_t depth = 3, size_t skip = 1) {
  void* pcs[20];
  int sizes[20];
  int frames = absl::GetStackFrames(pcs, sizes, depth, skip);
  char frame[20000];
  LOG(INFO) << "---------------------------------";
  for (int i = 0; i < frames; ++i) {
    if (absl::Symbolize(pcs[i], frame, sizeof(frame))) {
      LOG(INFO) << frame << " size: " << sizes[i];
    }
  }
}

}  // namespace uchen::utils