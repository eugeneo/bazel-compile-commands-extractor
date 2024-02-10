#include "uchen/utils.h"

#include <random>
#include <vector>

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

}  // namespace uchen::utils