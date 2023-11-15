#ifndef UCHEN_INDEX_H_
#define UCHEN_INDEX_H_

#include <array>
#include <cstddef>
#include <initializer_list>
#include <ostream>
#include <ranges>
#include <span>
#include <type_traits>

#include "absl/log/check.h"
#include "absl/strings/str_format.h"

namespace uchen {
namespace internal {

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
class Index;

template <size_t... Dims>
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

  size_t operator[](size_t i) const {
    DCHECK_LT(i, sizeof...(Dims));
    size_t result = 1;
    std::array<size_t, sizeof...(Dims)> dimensions = {Dims...};
    for (size_t j = dimensions.size() - 1; j > i; j--) {
      result *= dimensions[j];
    }
    return (index_ / result) % dimensions[i];
  }

  bool operator==(const Index& other) const { return index_ == other.index_; }

  Index& operator--() {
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

  Index& operator++() {
    ++index_;
    return *this;
  }

  Index operator++(int) {
    Index result = *this;
    ++index_;
    return result;
  }

  Index& operator+=(size_t offset) {
    index_ += offset;
    return *this;
  }

  Index& operator-=(size_t offset) {
    index_ -= offset;
    return *this;
  }

  size_t absolute_index() const { return index_; }

  size_t length() const { return sizeof...(Dims); }

  // Index one beyond the last element. This is useful for iterating over all
  // indexes in a way that is similar to STL.
  bool is_end() const { return index_ == (Dims * ...); }

  friend void PrintTo(const Index& index, std::ostream* os) {
    *os << "Index<";
    size_t i = 0;
    for (size_t d : {Dims...}) {
      if (i++ > 0) {
        *os << ", ";
      }
      *os << d;
    }
    *os << ">(" << size_t(index[0]);
    for (size_t i = 1; i < index.length(); i++) {
      *os << ", " << size_t(index[i]);
    }
    *os << ")";
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Index& index) {
    std::ostringstream oss;
    PrintTo(index, &oss);
    sink.Append(oss.str());
  }

 private:
  size_t index_ = 0;
};

template <size_t D1, size_t D2>
  requires(D1 > 0, D2 > 0)
Index<D2, D1> Transpose2d(const Index<D1, D2>& index) {
  return Index<D2, D1>({index[1], index[0]});
}

template <size_t... Dims>
  requires(sizeof...(Dims) > 0 && ((Dims > 0) && ...))
Index<Dims...> IndexFromAbsolute(size_t index) {
  DCHECK_LT(index, (Dims * ...)) << "Index out of bounds";
  return Index<Dims...>(index);
}

template <size_t... Dims>
  requires(sizeof...(Dims) > 0 && ((Dims > 0) && ...))
Index<Dims...> operator+(const Index<Dims...>& index, size_t offset) {
  return Index<Dims...>(index.absolute_index() + offset);
}

template <size_t... Dims>
std::ostream& operator<<(std::ostream& os, const Index<Dims...>& index) {
  PrintTo(index, &os);
  return os;
}

}  // namespace uchen

#endif  // UCHEN_INDEX_H_