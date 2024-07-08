#ifndef UCHEN_UTILS_CC_
#define UCHEN_UTILS_CC_

#include <cstddef>
#include <ostream>
#include <random>
#include <valarray>
#include <vector>

#include "absl/log/check.h"

namespace uchen {

namespace internal {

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

}  // namespace utils
}  // namespace uchen

#endif  // UCHEN_UTILS_CC_