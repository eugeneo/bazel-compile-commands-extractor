#ifndef UCHEN_INDEX_H_
#define UCHEN_INDEX_H_

#include <cstddef>

#include "absl/log/check.h"
#include "absl/strings/str_format.h"

namespace uchen {
namespace internal {

class ConstElementRef {
 public:
  ConstElementRef(size_t abs_index, size_t lower_dims, size_t this_dim)
      : const_abs_index_(abs_index),
        lower_dims_(lower_dims),
        this_dim_(this_dim) {}

  operator size_t() const { return value(); }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const ConstElementRef& element_ref) {
    absl::Format(&sink, "%ld", element_ref.value());
  }

 protected:
  size_t const_abs_index_;
  const size_t lower_dims_;
  const size_t this_dim_;
  size_t value() const { return (const_abs_index_ / lower_dims_) % this_dim_; }
};

class ElementRef : public ConstElementRef {
 public:
  ElementRef(size_t* abs_index, size_t lower_dims, size_t this_dim)
      : ConstElementRef(*abs_index, lower_dims, this_dim),
        abs_index_(abs_index) {}

  ElementRef(const ElementRef& other) = delete;
  ElementRef& operator=(const ElementRef& other) = delete;
  ElementRef(ElementRef&& other) = delete;
  ElementRef& operator=(ElementRef&& other) = delete;

  // Increment and decrement operators.
  size_t operator++(int) {
    size_t result = value();
    Update(1);
    return result;
  }

  // Increment and decrement operators.
  ElementRef& operator++() {
    Update(1);
    return *this;
  }

  // Increment and decrement operators.
  size_t operator--(int) {
    size_t result = value();
    Update(-1);
    return result;
  }

  // Increment and decrement operators.
  ElementRef& operator--() {
    Update(-1);
    return *this;
  }

 private:
  void Update(size_t delta) {
    DCHECK_LT(value() + delta, this_dim_);
    DCHECK_GE(value() + delta, 0);
    *abs_index_ += delta * lower_dims_;
    const_abs_index_ = *abs_index_;
  }

  size_t* abs_index_;
};

}  // namespace internal

template <size_t... Dims>
  requires(sizeof...(Dims) > 1 && ((Dims > 0) && ...))
class Index {
 public:
  explicit constexpr Index(std::array<size_t, sizeof...(Dims)> index) {
    auto it = index.begin();
    for (size_t dim : {Dims...}) {
      DCHECK_LT(*it, dim) << absl::StrFormat(
          "Index %d exceeds dimension %d at position %d", *it, dim,
          it - index.begin());
      index_ = index_ * dim + *(it++);
    }
  }

  internal::ConstElementRef operator[](size_t i) const {
    DCHECK_LT(i, sizeof...(Dims));
    size_t result = 1;
    std::array<size_t, sizeof...(Dims)> dimensions = {Dims...};
    for (size_t j = dimensions.size() - 1; j > i; j--) {
      result *= dimensions[j];
    }
    return ConstElementRef(index_, result, dimensions[i]);
  }

  internal::ElementRef operator[](size_t i) {
    DCHECK_LT(i, sizeof...(Dims));
    size_t result = 1;
    std::array<size_t, sizeof...(Dims)> dimensions = {Dims...};
    for (size_t j = dimensions.size() - 1; j > i; j--) {
      result *= dimensions[j];
    }
    return internal::ElementRef(&index_, result, dimensions[i]);
  }

  size_t absolute_index() const { return index_; }

 private:
  size_t index_ = 0;
};

}  // namespace uchen

#endif  // UCHEN_INDEX_H_