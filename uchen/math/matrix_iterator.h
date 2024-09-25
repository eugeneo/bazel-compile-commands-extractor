#ifndef UCHEN_MATH_MATRIX_ITERATOR_H
#define UCHEN_MATH_MATRIX_ITERATOR_H

#include <compare>
#include <cstddef>

namespace uchen::math::details {

class StridedIterator final {
 public:
  using difference_type = std::ptrdiff_t;
  using value_type = const float;

  StridedIterator(const float* data, std::ptrdiff_t stride)
      : data_(data), stride_(stride) {}

  StridedIterator() = default;
  StridedIterator(const StridedIterator& iterator) = default;

  float operator*() const { return *data_; }

  float operator[](difference_type t) const { return data_[t]; }

  StridedIterator& operator++() {
    data_ += stride_;
    return *this;
  }

  StridedIterator& operator--() {
    data_ -= stride_;
    return *this;
  }

  StridedIterator operator++(int) {
    StridedIterator it = *this;
    data_ += stride_;
    return it;
  }

  StridedIterator operator--(int) {
    StridedIterator it = *this;
    data_ -= stride_;
    return it;
  }

  StridedIterator& operator+=(std::ptrdiff_t dist) {
    data_ += (dist * stride_);
    return *this;
  }

  StridedIterator& operator-=(std::ptrdiff_t dist) {
    data_ -= (dist * stride_);
    return *this;
  }

  std::strong_ordering operator<=>(StridedIterator it) {
    return data_ <=> it.data_;
  }

  std::ptrdiff_t operator-(StridedIterator it) const {
    return data_ - it.data_;
  }

 private:
  const float* data_ = nullptr;
  std::ptrdiff_t stride_ = 1;
};

StridedIterator operator+(StridedIterator it, std::ptrdiff_t dist);
StridedIterator operator+(std::ptrdiff_t dist, StridedIterator it);
StridedIterator operator-(StridedIterator it, std::ptrdiff_t dist);
StridedIterator operator-(std::ptrdiff_t dist, StridedIterator it);
bool operator!=(StridedIterator it1, StridedIterator it2);
bool operator==(StridedIterator it1, StridedIterator it2);
bool operator<(StridedIterator it1, StridedIterator it2);
bool operator<=(StridedIterator it1, StridedIterator it2);
bool operator>(StridedIterator it1, StridedIterator it2);
bool operator>=(StridedIterator it1, StridedIterator it2);

}  // namespace uchen::math::details

#endif  // UCHEN_MATH_MATRIX_ITERATOR_H