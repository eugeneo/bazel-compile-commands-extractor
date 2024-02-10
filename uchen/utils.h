#ifndef UCHEN_UTILS_CC_
#define UCHEN_UTILS_CC_

#include <cstddef>
#include <ostream>
#include <random>
#include <valarray>
#include <vector>

#include "absl/log/check.h"

namespace std {

template <typename T>
std::ostream& operator<<(std::ostream& os, const std::valarray<T>& v) {
  if (v.size() == 0) {
    os << "{}";
    return os;
  }
  if (v.size() == 1) {
    os << v[0];
    return os;
  }
  os << "{";
  bool first = true;
  for (auto& e : v) {
    if (!first) {
      os << ", ";
    }
    os << e;
    first = false;
  }
  os << "}";
  return os;
}

inline std::ostream& operator<<(std::ostream& os, _Float16 v) {
  os << static_cast<float>(v);
  return os;
}

}  // namespace std

namespace uchen::utils {

std::vector<size_t> ShuffledIndexes(size_t max);

template <typename T>
std::vector<std::vector<T>> SplitInBatches(std::vector<T> data,
                                           size_t batches) {
  DCHECK_GT(batches, 0);
  size_t batch_size = data.size() / batches;
  size_t leftovers = data.size() % batches;
  std::vector<std::vector<T>> result;
  size_t next_start = 0;
  for (size_t i = 0; i < batches; ++i) {
    size_t start = next_start;
    next_start = start + batch_size + (i < leftovers ? 1 : 0);
    result.emplace_back(std::make_move_iterator(data.begin() + start),
                        std::make_move_iterator(data.begin() + next_start));
  }
  return result;
}

}  // namespace uchen::utils

#endif  // UCHEN_UTILS_CC_