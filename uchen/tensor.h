#ifndef UCHEN_TENSOR_H_

#define UCHEN_TENSOR_H_

#include <cstddef>
#include <string>

#include "absl/strings/str_format.h"

#include "uchen/value_holder.h"

namespace uchen {
namespace {
template <size_t Dim, size_t... Dims>
struct DimensionsString {
  std::string operator()() const {
    return absl::StrFormat("%ld, %s", Dim, DimensionsString<Dims...>()());
  }
};

template <size_t Dim>
struct DimensionsString<Dim> {
  std::string operator()() const { return absl::StrFormat("%ld", Dim); }
};

}  // namespace

template <typename V, size_t Dim, size_t... Dims>
class Tensor {
 public:
  using iterator = typename std::array<Tensor<V, Dims...>, Dim>::iterator;
  using const_iterator =
      typename std::array<Tensor<V, Dims...>, Dim>::const_iterator;
  using reverse_iterator =
      typename std::array<Tensor<V, Dims...>, Dim>::reverse_iterator;
  using const_reverse_iterator =
      typename std::array<Tensor<V, Dims...>, Dim>::const_reverse_iterator;

  constexpr Tensor() = default;

  constexpr Tensor(std::initializer_list<Tensor<V, Dims...>> values) {
    size_t i = 0;
    for (const Tensor<V, Dims...>& init : values) {
      values_[i++] = init;
      if (i == values_.size()) break;
    }
  }

  constexpr Tensor(Tensor<V, Dim, Dims...>&& other) = default;

  Tensor& operator=(Tensor<V, Dim, Dims...>&& other) = default;
  Tensor& operator=(const Tensor<V, Dim, Dims...>& other) = default;

  const Tensor<V, Dims...>& operator[](size_t i) const { return values_[i]; }
  Tensor<V, Dims...>& operator[](size_t i) { return values_[i]; }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Tensor<float, Dim, Dims...>& p) {
    sink.Append(absl::StrFormat("Tensor(%s)%s",
                                DimensionsString<Dim, Dims...>()(),
                                p.ElementsString()));
  }

  std::string ElementsString() const {
    std::string result = "{";
    for (size_t i = 0; i < values_.size(); ++i) {
      if (i != 0) result += ", ";
      result += absl::StrFormat("%v", values_[i].ElementsString());
    }
    return result + "}";
  }

  iterator begin() { return values_.begin(); }
  iterator end() { return values_.end(); }
  const_iterator begin() const { return values_.begin(); }
  const_iterator end() const { return values_.end(); }
  const_iterator cbegin() const { return values_.cbegin(); }
  const_iterator cend() const { return values_.cend(); }
  reverse_iterator rbegin() { return values_.rbegin(); }
  reverse_iterator rend() { return values_.rend(); }
  const_reverse_iterator rbegin() const { return values_.rbegin(); }
  const_reverse_iterator rend() const { return values_.rend(); }
  const_reverse_iterator crbegin() const { return values_.crbegin(); }
  const_reverse_iterator crend() const { return values_.crend(); }

 private:
  std::array<Tensor<V, Dims...>, Dim> values_;
};

template <typename V, size_t Dim>
class Tensor<V, Dim> {
 public:
  using iterator = typename std::array<V, Dim>::iterator;
  using const_iterator = typename std::array<V, Dim>::const_iterator;
  using reverse_iterator = typename std::array<V, Dim>::reverse_iterator;
  using const_reverse_iterator =
      typename std::array<V, Dim>::const_reverse_iterator;

  constexpr Tensor() {
    for (size_t i = 0; i < Dim; ++i) {
      values_[i] = 0;
    }
  }

  constexpr Tensor(std::initializer_list<V> values) {
    size_t i = 0;
    for (const V& init : values) {
      values_[i++] = init;
      if (i == values_.size()) break;
    }
    for (; i < values_.size(); ++i) {
      values_[i] = 0;
    }
  }

  constexpr Tensor(Tensor<V, Dim>&& other) = default;

  const V& operator[](size_t i) const { return values_[i]; }
  V& operator[](size_t i) { return values_[i]; }

  Tensor& operator=(Tensor<V, Dim>&& other) = default;
  Tensor& operator=(const Tensor<V, Dim>& other) = default;

  size_t size() const { return Dim; }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Tensor<float, Dim>& p) {
    sink.Append(absl::StrFormat("Tensor(%ld)%s", Dim, p.ElementsString()));
  }

  std::string ElementsString() const {
    std::string result = "{";
    for (size_t i = 0; i < values_.size(); ++i) {
      if (i != 0) result += ", ";
      result += absl::StrFormat("%4.4f", values_[i]);
    }
    return result + "}";
  }

  iterator begin() { return values_.begin(); }
  iterator end() { return values_.end(); }
  const_iterator begin() const { return values_.begin(); }
  const_iterator end() const { return values_.end(); }
  const_iterator cbegin() const { return values_.cbegin(); }
  const_iterator cend() const { return values_.cend(); }
  reverse_iterator rbegin() { return values_.rbegin(); }
  reverse_iterator rend() { return values_.rend(); }
  const_reverse_iterator rbegin() const { return values_.rbegin(); }
  const_reverse_iterator rend() const { return values_.rend(); }
  const_reverse_iterator crbegin() const { return values_.crbegin(); }
  const_reverse_iterator crend() const { return values_.crend(); }

 private:
  std::array<V, Dim> values_;
};

template <typename V, size_t Dim, size_t... Dims>
bool operator==(const Tensor<V, Dim, Dims...>& t1,
                const Tensor<V, Dim, Dims...>& t2) {
  return std::equal(t1.begin(), t1.end(), t2.begin(), t2.end());
}

// Matrix x Matrix
template <typename V1, typename V2, size_t CommonDim, size_t Dim1, size_t Dim2>
auto operator*(const Tensor<V1, Dim1, CommonDim>& t1,
               const Tensor<V2, CommonDim, Dim2>& t2)
    -> Tensor<decltype(V1() * V2()), Dim1, Dim2> {
  Tensor<decltype(V1() * V2()), Dim1, Dim2> result;
  auto t = Transpose(t2);
  for (size_t i = 0; i < Dim1; ++i) {
    for (size_t j = 0; j < Dim2; ++j) {
      result[i][j] = t1[i] * t[j];
    }
  }
  return result;
}

// Matrix x Vector
template <typename V1, size_t Dim1, size_t Dim2, typename V2>
auto operator*(const Tensor<V1, Dim1, Dim2>& t1, const Tensor<V2, Dim2>& t2)
    -> Tensor<decltype(V1() * V2()), Dim1> {
  Tensor<decltype(V1() * V2()), Dim1> result;
  for (size_t i = 0; i < Dim1; ++i) {
    result[i] += t1[i] * t2;
  }
  return result;
}

// Vector x Vector
template <typename V1, typename V2, size_t Dim>
auto operator*(const Tensor<V1, Dim>& t1, const Tensor<V2, Dim>& t2)
    -> decltype(V1() * V2()) {
  decltype(V1() * V2()) result = decltype(V1() * V2())();
  for (size_t i = 0; i < Dim; ++i) {
    result += t1[i] * t2[i];
  }
  return result;
}

template <typename V, size_t Dim1, size_t Dim2>
Tensor<V, Dim2, Dim1> Transpose(const Tensor<V, Dim1, Dim2>& t) {
  Tensor<V, Dim2, Dim1> result;
  for (size_t i = 0; i < Dim1; ++i) {
    for (size_t j = 0; j < Dim2; ++j) {
      result[j][i] = t[i][j];
    }
  }
  return result;
}

template <size_t... Dims>
using FloatTensor = Tensor<float, Dims...>;

}  // namespace uchen

#endif  // UCHEN_TENSOR_H_