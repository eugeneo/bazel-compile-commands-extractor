#ifndef UCHEN_MATH_MATRIX_H
#define UCHEN_MATH_MATRIX_H

#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ostream>
#include <span>
#include <type_traits>
#include <utility>

#include "absl/log/log.h"  // IWYU pragma: keep
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"

#include "uchen/math/concepts.h"
#include "uchen/math/primitives.h"

namespace uchen::math {

enum class MatrixTag {
  kRowMajor,
  kColumnMajor,
};

template <MatrixTag Tag, typename M>
class MatrixIterator {
 private:
  using Deref =
      std::conditional_t<Tag == MatrixTag::kRowMajor,
                         decltype(std::declval<M>().GetRowMajor(0)),
                         decltype(std::declval<M>().GetColumnMajor(0))>;

 public:
  using difference_type = std::ptrdiff_t;
  using value_type = float;

  MatrixIterator() : matrix_(nullptr), index_(0) {}
  MatrixIterator(const MatrixIterator&) = default;
  MatrixIterator(MatrixIterator&&) = default;
  MatrixIterator(M* matrix, size_t index) : matrix_(matrix), index_(index) {}

  MatrixIterator& operator=(const MatrixIterator& other) {
    matrix_ = other.matrix_;
    index_ = other.index_;
    return *this;
  }

  MatrixIterator& operator=(MatrixIterator&&) = default;

  std::strong_ordering operator<=>(const MatrixIterator& other) const {
    if (matrix_ == other.matrix_) {
      return index_ <=> other.index_;
    } else {
      return matrix_ <=> other.matrix_;
    }
  }

  bool operator==(const MatrixIterator& other) const = default;

  MatrixIterator& operator++() {
    ++index_;
    return *this;
  }

  MatrixIterator operator++(int) {
    MatrixIterator copy = *this;
    ++index_;
    return copy;
  }

  MatrixIterator& operator--() {
    --index_;
    return *this;
  }

  MatrixIterator operator--(int) {
    MatrixIterator copy = *this;
    --index_;
    return copy;
  }

  Deref operator*() const {
    if constexpr (Tag == MatrixTag::kRowMajor) {
      return matrix_->GetRowMajor(index_);
    } else {
      return matrix_->GetColumnMajor(index_);
    }
  }

 private:
  M* matrix_;
  size_t index_;
};

class MatrixBase {
 public:
  virtual ~MatrixBase() = default;

  virtual float GetRowMajor(size_t index) const = 0;
  virtual float GetColumnMajor(size_t index) const = 0;
};

class WriteableMatrixBase : public MatrixBase {
 public:
  virtual void SetRowMajor(size_t index) = 0;
  virtual void SetColumnMajor(size_t index) = 0;
};

template <uint32_t R, uint32_t C, MatrixTag Tag, Indexable Store>
  requires(R > 0 && C > 0)
class Matrix final : public MatrixBase {
 public:
  static constexpr uint32_t Rows = R;
  static constexpr uint32_t Columns = C;
  static constexpr bool RowWise = Tag != MatrixTag::kColumnMajor;
  static constexpr bool ColumnWise = Tag != MatrixTag::kRowMajor;
  using StoreType = Store;

  using value_type = float;

  template <typename... Args>
  explicit constexpr Matrix(Args&&... args)
      : store_(std::forward<Args>(args)...) {}

  constexpr Matrix(std::array<float, R * C> init) : store_(std::move(init)) {}

  template <MatrixTag T, Indexable S>
  constexpr Matrix(const Matrix<R, C, T, S>& other) {
    CopyMatrix(other);
  }

  constexpr Matrix(const std::invocable<Matrix&> auto& fn) {
    std::invoke(fn, *this);
  }

  ~Matrix() override = default;

  auto begin() const { return begin_iterator<MatrixTag::kRowMajor>(this); }

  auto begin() { return begin_iterator<MatrixTag::kRowMajor>(this); }

  auto begin_across() const {
    return begin_iterator<MatrixTag::kColumnMajor>(this);
  }

  auto begin_across() { return begin_iterator<MatrixTag::kColumnMajor>(this); }

  auto end() const { return end_iterator<MatrixTag::kRowMajor>(this); }

  auto end() { return end_iterator<MatrixTag::kRowMajor>(this); }

  auto end_across() const {
    return end_iterator<MatrixTag::kColumnMajor>(this);
  }

  auto end_across() { return end_iterator<MatrixTag::kColumnMajor>(this); }

  float GetRowMajor(size_t index) const override {
    return store_[RowMajorIndexToNative(index)];
  }

  template <typename M = Matrix>
    requires(Writable<typename M::StoreType>)
  float& GetRowMajor(size_t index) {
    return store_[RowMajorIndexToNative(index)];
  }

  float GetColumnMajor(size_t index) const override {
    return store_[ColumnMajorIndexToNative(index)];
  }

  template <typename M = Matrix>
    requires(Writable<typename M::StoreType>)
  float& GetColumnMajor(size_t index) {
    return store_[ColumnMajorIndexToNative(index)];
  }

  template <MatrixTag T, Indexable S>
  Matrix& operator=(const Matrix<R, C, T, S>& other) {
    CopyMatrix(other);
    return *this;
  }

  Matrix& operator=(const std::invocable<Matrix&> auto& fn) {
    std::invoke(fn, *this);
    return *this;
  }

  template <MatrixTag T, Indexable S>
  Matrix& operator+=(const Matrix<R, C, T, S>& other) {
    for (size_t i = 0; i < R * C; ++i) {
      store_[i] += other.GetRowMajor(i);
    }
    return *this;
  }

  template <MatrixTag T, Indexable S>
  Matrix& operator-=(const Matrix<R, C, T, S>& other) {
    for (size_t i = 0; i < R * C; ++i) {
      store_[i] -= other.GetRowMajor(i);
    }
    return *this;
  }

  Matrix& operator*=(float f) {
    for (size_t i = 0; i < R * C; ++i) {
      store_[i] *= f;
    }
    return *this;
  }

  Matrix& operator/=(float f) {
    for (size_t i = 0; i < R * C; ++i) {
      store_[i] /= f;
    }
    return *this;
  }

  template <MatrixTag T, Indexable S>
  bool operator==(const Matrix<R, C, T, S>& other) const {
    return std::equal(begin(), end(), other.begin());
  }

  auto transposed() {
    constexpr MatrixTag T = Tag == MatrixTag::kRowMajor
                                ? MatrixTag::kColumnMajor
                                : MatrixTag::kRowMajor;
    if constexpr (std::is_convertible_v<Store, std::span<float>>) {
      return Matrix<C, R, T, std::span<float>>(store_);
    } else if constexpr (std::is_convertible_v<Store, std::span<const float>>) {
      return Matrix<C, R, T, std::span<const float>>(store_);
    } else {
      return Matrix<C, R, T, Store>(store_);
    }
  }

  const Store& store() const { return store_; }
  Store& store() { return store_; }

 private:
  static constexpr bool kNativeIterator =
      (Iterable<Store> && Tag == MatrixTag::kRowMajor) || (R == 1 || C == 1);

  static constexpr size_t RowMajorIndexToNative(size_t index) {
    return Tag == MatrixTag::kRowMajor ? index : index / C + index % C * R;
  }

  static constexpr size_t ColumnMajorIndexToNative(size_t index) {
    return Tag == MatrixTag::kColumnMajor ? index : index / R + index % R * C;
  }

  template <MatrixTag T>
  static auto begin_iterator(auto* matrix) {
    if constexpr (Iterable<Store> && T == Tag) {
      return matrix->store_.begin();
    } else {
      return MatrixIterator<T, std::remove_pointer_t<decltype(matrix)>>(matrix,
                                                                        0);
    }
  }

  template <MatrixTag T>
  static auto end_iterator(auto* matrix) {
    if constexpr (Iterable<Store> && T == Tag) {
      return matrix->store_.end();
    } else {
      return MatrixIterator<T, std::remove_pointer_t<decltype(matrix)>>(matrix,
                                                                        R * C);
    }
  }

  template <MatrixTag T, Indexable S>
  void CopyMatrix(const Matrix<R, C, T, S>& other) {
    if constexpr (T == MatrixTag::kColumnMajor &&
                  Tag == MatrixTag::kColumnMajor) {
      std::copy(other.begin_across(), other.end_across(), begin_across());
    } else {
      std::copy(other.begin(), other.end(), begin());
    }
  }

  Store store_;
};

namespace details {

template <size_t C, std::invocable<uint32_t, uint32_t> Fn, MatrixTag Tag>
class TwoArgIndexable {
 public:
  constexpr TwoArgIndexable(Fn&& fn) : fn_(std::forward<Fn>(fn)) {}

  float operator[](size_t i) const {
    return std::invoke(fn_, Row(i), Column(i));
  }
  template <typename Func = Fn>
    requires(requires(Func f) {
      { std::invoke(f, 0, 0) } -> std::assignable_from<float>;
    })
  float& operator[](size_t i) {
    return std::invoke(fn_, Row(i), Column(i));
  }

 private:
  static constexpr uint32_t Row(size_t i) {
    return static_cast<uint32_t>(Tag == MatrixTag::kRowMajor ? i / C : i % C);
  }
  static constexpr uint32_t Column(size_t i) {
    return static_cast<uint32_t>(Tag == MatrixTag::kRowMajor ? i % C : i / C);
  }

  Fn fn_;
};

template <std::invocable<size_t> Fn>
class SingleArgIndexable {
 public:
  constexpr SingleArgIndexable(Fn&& fn) : fn_(std::forward<Fn>(fn)) {}

  float operator[](size_t i) const { return std::invoke(fn_, i); }
  template <typename Func = Fn>
    requires(requires(Func f) {
      { f(0) } -> std::assignable_from<float>;
    })
  float& operator[](size_t i) {
    return std::invoke(fn_, i);
  }

 private:
  Fn fn_;
};

template <uint32_t R, uint32_t RC, uint32_t C, MatrixTag T1, Indexable S1,
          MatrixTag T2, Indexable S2>
class Multiplication {
 public:
  Multiplication(const Matrix<R, RC, T1, S1>* a, const Matrix<RC, C, T2, S2>* b)
      : a_(*a), b_(*b) {}

  template <MatrixTag T, typename S>
  void operator()(Matrix<R, C, T, S>& result) const {
    for (uint32_t r = 0; r < R; ++r) {
      for (uint32_t c = 0; c < C; ++c) {
        float sum = 0;
        for (uint32_t rc = 0; rc < RC; ++rc) {
          sum += a_.GetRowMajor(r * RC + rc) * b_.GetRowMajor(rc * C + c);
        }
        result.GetRowMajor(r * C + c) = sum;
      }
    }
  }

 private:
  const Matrix<R, RC, T1, S1>& a_;
  const Matrix<RC, C, T2, S2>& b_;
};

template <uint32_t R, uint32_t RC, uint32_t C, ContinuousStore S1,
          ContinuousStore S2>
class Multiplication<R, RC, C, MatrixTag::kRowMajor, S1,
                     MatrixTag::kColumnMajor, S2> {
 public:
  Multiplication(const Matrix<R, RC, MatrixTag::kRowMajor, S1>* a,
                 const Matrix<RC, C, MatrixTag::kColumnMajor, S2>* b)
      : a_(*a), b_(*b) {}

  template <typename S>
  void operator()(Matrix<R, C, MatrixTag::kRowMajor, S>& result) const {
    std::span<const float> a = a_.store();
    std::span<const float> b = b_.store();
    auto it = result.begin();
    for (size_t row = 0; row < R; ++row) {
      for (size_t column = 0; column < C; ++column) {
        *it = DotProduct(a.subspan(row * RC, RC), b.subspan(column * RC, RC));
        ++it;
      }
    }
  }

  template <typename S>
  void operator()(Matrix<R, C, MatrixTag::kColumnMajor, S>& result) const {
    std::span<const float> a = a_.store();
    std::span<const float> b = b_.store();
    auto it = result.begin_across();
    for (size_t column = 0; column < C; ++column) {
      for (size_t row = 0; row < R; ++row) {
        *it = DotProduct(a.subspan(row * RC, RC), b.subspan(column * RC, RC));
        ++it;
      }
    }
  }

 private:
  const Matrix<R, RC, MatrixTag::kRowMajor, S1>& a_;
  const Matrix<RC, C, MatrixTag::kColumnMajor, S2>& b_;
};

template <uint32_t R, uint32_t RC, uint32_t C, ContinuousStore S1, MatrixTag T2,
          ContinuousStore S2>
  requires(T2 == MatrixTag::kRowMajor || C == 1)
class Multiplication<R, RC, C, MatrixTag::kColumnMajor, S1, T2, S2> {
 public:
  Multiplication(const Matrix<R, RC, MatrixTag::kColumnMajor, S1>* a,
                 const Matrix<RC, C, T2, S2>* b)
      : a_(*a), b_(*b) {}

  template <MatrixTag T, typename S>
  void operator()(Matrix<R, C, T, S>& result) const {
    for (uint32_t r = 0; r < R; ++r) {
      for (uint32_t c = 0; c < C; ++c) {
        float sum = 0;
        for (uint32_t rc = 0; rc < RC; ++rc) {
          sum += a_.GetRowMajor(r * RC + rc) * b_.GetRowMajor(rc * C + c);
        }
        result.GetRowMajor(r * C + c) = sum;
      }
    }
  }

  template <MatrixTag T, ContinuousStore S>
    requires(T == MatrixTag::kColumnMajor || C == 1)
  void operator()(Matrix<R, C, T, S>& result) const {
    std::span a = a_.store();
    std::span b = b_.store();
    std::span<float> out = result.store();
    std::fill(out.begin(), out.end(), 0.f);
    for (uint32_t c = 0; c < C; ++c) {
      MatrixByVector(a, b.subspan(c * RC, RC), out.subspan(c * R, R));
    }
  }

 private:
  const Matrix<R, RC, MatrixTag::kColumnMajor, S1>& a_;
  const Matrix<RC, C, T2, S2>& b_;
};

}  // namespace details

template <uint32_t R, uint32_t C>
using RowMajorMatrix =
    Matrix<R, C, MatrixTag::kRowMajor, std::array<float, R * C>>;
template <uint32_t R, uint32_t C>
using ColumnMajorMatrix =
    Matrix<R, C, MatrixTag::kColumnMajor, std::array<float, R * C>>;

template <uint32_t R, uint32_t C, MatrixTag Tag = MatrixTag::kRowMajor>
auto MakeMatrix(Indexable auto&& fn) {
  using F = std::remove_cvref_t<decltype(fn)>;
  return Matrix<R, C, Tag, F>(std::forward<F>(fn));
}

template <uint32_t R, uint32_t C, MatrixTag Tag = MatrixTag::kRowMajor>
auto MakeMatrix(std::invocable<uint32_t, uint32_t> auto&& fn) {
  using F = std::remove_cvref_t<decltype(fn)>;
  return Matrix<R, C, Tag, details::TwoArgIndexable<C, F, Tag>>(
      details::TwoArgIndexable<C, F, Tag>(std::forward<F>(fn)));
}

template <uint32_t R, uint32_t C, MatrixTag Tag = MatrixTag::kRowMajor>
auto MakeMatrix(std::invocable<size_t> auto&& fn) {
  using F = std::remove_cvref_t<decltype(fn)>;
  return Matrix<R, C, Tag, details::SingleArgIndexable<F>>(
      details::SingleArgIndexable(std::forward<F>(fn)));
}

template <uint32_t R, uint32_t C = 1>
Matrix<R, C, MatrixTag::kColumnMajor, std::span<float>> AsColumnMajorView(
    std::array<float, R * C>& data) {
  return Matrix<R, C, MatrixTag::kColumnMajor, std::span<float>>(
      std::span<float>(data));
}

template <uint32_t R, uint32_t C = 1>
Matrix<R, C, MatrixTag::kColumnMajor, std::span<float>> AsColumnMajorView(
    std::span<float> data) {
  return Matrix<R, C, MatrixTag::kColumnMajor, std::span<float>>(data);
}

template <uint32_t R, uint32_t C = 1>
Matrix<R, C, MatrixTag::kColumnMajor, std::span<const float>> AsColumnMajorView(
    std::span<const float> data) {
  return Matrix<R, C, MatrixTag::kColumnMajor, std::span<const float>>(data);
}

template <uint32_t R, uint32_t C = 1>
Matrix<R, C, MatrixTag::kRowMajor, std::span<float>> AsRowMajorView(
    std::array<float, R * C>& data) {
  return Matrix<R, C, MatrixTag::kRowMajor, std::span<float>>(
      std::span<float>(data));
}

template <uint32_t R, uint32_t C = 1>
Matrix<R, C, MatrixTag::kRowMajor, std::span<float>> AsRowMajorView(
    std::span<float> data) {
  return Matrix<R, C, MatrixTag::kRowMajor, std::span<float>>(data);
}

template <uint32_t R, uint32_t C = 1>
Matrix<R, C, MatrixTag::kRowMajor, std::span<const float>> AsRowMajorView(
    std::span<const float> data) {
  return Matrix<R, C, MatrixTag::kRowMajor, std::span<const float>>(data);
}

template <uint32_t R, uint32_t C, MatrixTag T1, Indexable S1, MatrixTag T2,
          Indexable S2>
auto operator+(const Matrix<R, C, T1, S1>& a, const Matrix<R, C, T2, S2>& b) {
  return MakeMatrix<R, C>(
      [&](size_t i) { return a.GetRowMajor(i) + b.GetRowMajor(i); });
}

template <uint32_t R, uint32_t RC, uint32_t C, MatrixTag T1, Indexable S1,
          MatrixTag T2, Indexable S2>
auto operator*(const Matrix<R, RC, T1, S1>& a, const Matrix<RC, C, T2, S2>& b) {
  return details::Multiplication(&a, &b);
}

template <
    uint32_t R, uint32_t C, MatrixTag T, Indexable S,
    std::invocable<Matrix<R, C, MatrixTag::kRowMajor, std::span<float, R * C>>&>
        Op>
auto operator+(const Op& op, const Matrix<R, C, T, S>& m) {
  return [&]<MatrixTag T2, Indexable S2>(Matrix<R, C, T2, S2>& result) {
    std::invoke(op, result);
    result += m;
  };
}

template <uint32_t R, uint32_t C, MatrixTag T, Indexable S>
void AbslStringify(auto& sink, const Matrix<R, C, T, S>& p) {
  constexpr size_t MaxElements = 15;
  absl::Format(&sink, "(%ld,%ld){", R, C);
  size_t logged = 0;
  for (float f : p) {
    if (logged >= MaxElements) {
      break;
    } else if (logged > 0) {
      absl::Format(&sink, ",");
    }
    absl::Format(&sink, "%g", f);
    logged++;
  }
  if (logged >= MaxElements) {
    absl::Format(&sink, ",...");
  }
  absl::Format(&sink, "}");
}

template <uint32_t R, uint32_t C, MatrixTag T, Indexable S>
std::ostream& operator<<(std::ostream& stream,
                         const Matrix<R, C, T, S>& matrix) {
  stream << absl::StrCat(matrix);
  return stream;
}

}  // namespace uchen::math

#endif  // UCHEN_MATH_MATRIX_H