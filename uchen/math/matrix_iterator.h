#ifndef UCHEN_MATH_MATRIX_ITERATOR_H
#define UCHEN_MATH_MATRIX_ITERATOR_H

#include <compare>
#include <cstddef>
#include <iterator>

namespace uchen::math::details {

class MatrixIterator final {
 public:
  using difference_type = std::ptrdiff_t;
  using value_type = const float;
  using iterator_category = std::forward_iterator_tag;

  MatrixIterator(const float* data, std::ptrdiff_t stride)
      : data_(data), stride_(stride) {
    static_assert(std::forward_iterator<MatrixIterator>);
  }

  MatrixIterator() = default;
  MatrixIterator(const MatrixIterator& iterator) = default;

  float operator*() const { return *data_; }

  float operator[](difference_type t) const { return data_[t]; }

  MatrixIterator& operator++() {
    data_ += stride_;
    return *this;
  }

  MatrixIterator& operator--() {
    data_ -= stride_;
    return *this;
  }

  MatrixIterator operator++(int) {
    MatrixIterator it = *this;
    data_ += stride_;
    return it;
  }

  MatrixIterator operator--(int) {
    MatrixIterator it = *this;
    data_ -= stride_;
    return it;
  }

  MatrixIterator& operator+=(std::ptrdiff_t dist) {
    data_ += (dist * stride_);
    return *this;
  }

  MatrixIterator& operator-=(std::ptrdiff_t dist) {
    data_ -= (dist * stride_);
    return *this;
  }

  std::ptrdiff_t operator-(MatrixIterator it) const { return data_ - it.data_; }

  std::strong_ordering operator<=>(const MatrixIterator& it) const {
    return data_ <=> it.data_;
  }

  bool operator==(const MatrixIterator& it) const = default;

  std::ptrdiff_t stride() const { return stride_; }

  const float* ptr() const { return data_; }

 private:
  const float* data_ = nullptr;
  std::ptrdiff_t stride_ = 1;
};

MatrixIterator operator+(MatrixIterator it, std::ptrdiff_t dist);
MatrixIterator operator+(std::ptrdiff_t dist, MatrixIterator it);
MatrixIterator operator-(MatrixIterator it, std::ptrdiff_t dist);
MatrixIterator operator-(std::ptrdiff_t dist, MatrixIterator it);

template <typename M>
class NewIterator {
 public:
  using difference_type = std::ptrdiff_t;
  using value_type = const float;

  explicit NewIterator() = default;

  NewIterator(const M& m, size_t ind) : m_(m), ind_(ind) {}

  const float operator*() const {
    return m_.Get(ind_, (ind_ % M::Columns) * M::Rows + ind_ / M::Columns);
  }

  NewIterator& operator++() {
    ++ind_;
    return *this;
  }

  NewIterator operator++(int) {
    NewIterator it = *this;
    ++ind_;
    return it;
  }

  std::strong_ordering operator<=>(const NewIterator& it) const {
    return ind_ <=> it.ind_;
  }

  bool operator==(const NewIterator& it) const { return ind_ == it.ind_; }

 private:
  const M& m_;
  size_t ind_;
};

}  // namespace uchen::math::details

#endif  // UCHEN_MATH_MATRIX_ITERATOR_H