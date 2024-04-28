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

namespace uchen {

namespace internal {

template <typename V>
auto MultiplyWithFloat16Fix(const auto& a, const std::valarray<V>& b) {
  return a * b;
}

// Can't cast _Float16 to float, so we need to do this.
inline std::valarray<float> MultiplyWithFloat16Fix(
    const auto& a, const std::valarray<_Float16>& b) {
  std::valarray<float> b_float(b.size());
  for (size_t i = 0; i < b.size(); ++i) {
    b_float[i] = static_cast<float>(b[i]);
  }
  return a * b_float;
}

class Deletable {
 public:
  virtual ~Deletable() = default;
  virtual std::unique_ptr<Deletable> Clone() const = 0;
};

template <typename V>
class DeletableHolder : public Deletable {
 public:
  explicit DeletableHolder(V v) : v_(std::forward<V>(v)) {}

  std::unique_ptr<Deletable> Clone() const override {
    return std::unique_ptr<Deletable>(new DeletableHolder(v_));
  }

 private:
  V v_;
};

}  // namespace internal

namespace utils {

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

template <typename T>
std::valarray<float> ToFloatValarray(const std::valarray<T>& v) {
  if constexpr (std::is_same_v<T, float>) {
    return v;
  } else {
    std::valarray<float> result(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
      result[i] = static_cast<float>(v[i]);
    }
    return result;
  }
}

}  // namespace utils
}  // namespace uchen

#endif  // UCHEN_UTILS_CC_