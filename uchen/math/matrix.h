#ifndef UCHEN_MATH_CORE_H
#define UCHEN_MATH_CORE_H

#include <sys/types.h>

#include <algorithm>
#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ostream>
#include <type_traits>
#include <utility>

#include "absl/log/log.h"  // IWYU pragma: keep
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"

#include "uchen/math/concepts.h"

namespace uchen::math {

template <typename M>
class MatrixIterator {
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

  float operator*() const { return matrix_->GetRowMajor(index_); }

  template <typename Mat = M>
    requires(requires(Mat m) {
      { m.GetRowMajor(0) } -> std::assignable_from<float>;
    })
  float& operator*() {
    return matrix_->GetRowMajor(index_);
  }

 private:
  M* matrix_;
  size_t index_;
};

enum class MatrixTag {
  kRowMajor,
  kColumnMajor,
};

template <uint32_t R, uint32_t C, MatrixTag Tag, Indexable Store>
  requires(R > 0 && C > 0)
class Matrix {
 public:
  static constexpr uint32_t Rows = R;
  static constexpr uint32_t Columns = C;
  static constexpr bool RowWise = Tag != MatrixTag::kColumnMajor;
  static constexpr bool ColumnWise = Tag != MatrixTag::kRowMajor;

  using value_type = float;

  template <typename... Args>
  explicit constexpr Matrix(Args&&... args)
      : store_(std::forward<Args>(args)...) {}

  constexpr Matrix(std::array<float, R * C> init) : store_(std::move(init)) {}

  template <MatrixTag T, Indexable S>
  constexpr Matrix(const Matrix<R, C, T, S>& other) {
    std::copy(other.begin(), other.end(), begin());
  }

  constexpr Matrix(const std::invocable<Matrix&> auto& fn) {
    std::invoke(fn, *this);
  }

  auto begin() const {
    if constexpr (kNativeIterator) {
      return store_.begin();
    } else {
      return MatrixIterator(this, 0);
    }
  }

  auto begin() {
    if constexpr (kNativeIterator) {
      return store_.begin();
    } else {
      return MatrixIterator(this, 0);
    }
  }

  auto end() const {
    if constexpr (kNativeIterator) {
      return store_.end();
    } else {
      return MatrixIterator(this, R * C);
    }
  }

  auto end() {
    if constexpr (kNativeIterator) {
      return store_.end();
    } else {
      return MatrixIterator(this, R * C);
    }
  }

  float GetRowMajor(size_t index) const {
    if constexpr (Tag != MatrixTag::kColumnMajor) {
      return store_[index];
    } else {
      size_t r = index / C;
      size_t c = index % C;
      return store_[r + c * R];
    }
  }

  template <typename Func = Store>
    requires(requires(Func f) {
      { f[0] } -> std::assignable_from<float>;
    })
  float& GetRowMajor(size_t index) {
    if constexpr (Tag != MatrixTag::kColumnMajor) {
      return store_[index];
    } else {
      size_t r = index / C;
      size_t c = index % C;
      return store_[r + c * R];
    }
  }

  template <MatrixTag T, Indexable S>
  Matrix& operator=(const Matrix<R, C, T, S>& other) {
    std::copy(other.begin(), other.end(), begin());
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

 private:
  static constexpr size_t kNativeIterator =
      (Iterable<Store> && Tag == MatrixTag::kRowMajor) || (R == 1 || C == 1);

  Store store_;
};

namespace details {

template <size_t C, std::invocable<uint32_t, uint32_t> Fn>
class TwoArgIndexable {
 public:
  constexpr TwoArgIndexable(Fn&& fn) : fn_(std::forward<Fn>(fn)) {}

  float operator[](size_t i) const {
    return std::invoke(fn_, static_cast<uint32_t>(i / C),
                       static_cast<uint32_t>(i % C));
  }
  template <typename Func = Fn>
    requires(requires(Func f) {
      { std::invoke(f, 0, 0) } -> std::assignable_from<float>;
    })
  float& operator[](size_t i) {
    return std::invoke(fn_, static_cast<uint32_t>(i / C),
                       static_cast<uint32_t>(i % C));
  }

 private:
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
  return Matrix<R, C, Tag, details::TwoArgIndexable<C, F>>(
      details::TwoArgIndexable<C, F>(std::forward<F>(fn)));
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

#endif  // UCHEN_MATH_CORE_H