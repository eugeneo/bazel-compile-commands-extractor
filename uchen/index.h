#ifndef UCHEN_INDEX_H_
#define UCHEN_INDEX_H_

#include <array>
#include <cstddef>
#include <initializer_list>
#include <ranges>
#include <span>
#include <type_traits>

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

template <size_t... Dims>
  requires(sizeof...(Dims) > 1 && ((Dims > 0) && ...))
size_t AbsoluteFromSpan(const std::initializer_list<size_t>& indexes) {
  DCHECK_EQ(indexes.size(), sizeof...(Dims));
  size_t result = 0;
  auto it = indexes.begin();
  for (size_t dim : {Dims...}) {
    // DCHECK_NE(it, indexes.end());
    result = result * dim + *(it++);
  }
  return result;
}

}  // namespace internal

template <size_t... Dims>
  requires(sizeof...(Dims) > 1 && ((Dims > 0) && ...))
class Index;

template <size_t... Dims>
struct Transposed {};

template <size_t D1, size_t D2>
  requires(D1 > 0, D2 > 0)
struct Transposed<D1, D2> {
  using Type = Index<D2, D1>;
};

template <size_t... Dims>
  requires(sizeof...(Dims) > 1 && ((Dims > 0) && ...))
class Index {
 public:
  constexpr Index() = default;
  explicit constexpr Index(size_t index) : index_(index) {}

  template <typename... Args>
    requires(sizeof...(Args) > 1 && ((std::is_integral_v<Args>)&&...))
  constexpr Index(Args... args)
      : index_(internal::AbsoluteFromSpan<Dims...>(
            {static_cast<size_t>(args)...})) {}

  constexpr Index(std::initializer_list<size_t> index)
      : index_(internal::AbsoluteFromSpan<Dims...>(index)) {
    DCHECK_EQ(index.size(), sizeof...(Dims));
  }

  internal::ConstElementRef operator[](size_t i) const {
    DCHECK_LT(i, sizeof...(Dims));
    size_t result = 1;
    std::array<size_t, sizeof...(Dims)> dimensions = {Dims...};
    for (size_t j = dimensions.size() - 1; j > i; j--) {
      result *= dimensions[j];
    }
    return internal::ConstElementRef(index_, result, dimensions[i]);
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

  bool operator==(const Index& other) const { return index_ == other.index_; }

  Index operator--() {
    DCHECK_GT(index_, 0);
    --index_;
    return *this;
  }

  Index operator--(int) {
    DCHECK_GT(index_, 0);
    Index result = *this;
    --index_;
    return result;
  }

  Index operator++() {
    ++index_;
    return *this;
  }

  Index operator++(int) {
    Index result = *this;
    ++index_;
    return result;
  }

  size_t absolute_index() const { return index_; }

  size_t length() const { return sizeof...(Dims); }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Index& index) {
    std::ostringstream oss;
    oss << "Index(" << size_t(index[0]);
    for (size_t i = 1; i < index.length(); i++) {
      oss << ", " << size_t(index[i]);
    }
    oss << ")";
    sink.Append(oss.str());
  }

  // Index one beyond the last element. This is useful for iterating over all
  // indexes in a way that is similar to STL.
  bool is_end() const { return index_ == (Dims * ...); }

 private:
  size_t index_ = 0;
};

template <size_t D1, size_t D2>
  requires(D1 > 0, D2 > 0)
Index<D2, D1> Transpose2d(const Index<D1, D2>& index) {
  return Index<D2, D1>({index[1], index[0]});
}

template <size_t... Dims>
  requires(sizeof...(Dims) > 1 && ((Dims > 0) && ...))
Index<Dims...> IndexFromAbsolute(size_t index) {
  DCHECK_LT(index, (Dims * ...)) << "Index out of bounds";
  return Index<Dims...>(index);
}

}  // namespace uchen

#endif  // UCHEN_INDEX_H_