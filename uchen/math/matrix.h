#ifndef UCHEN_MATH_MATRIX_H
#define UCHEN_MATH_MATRIX_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <ostream>
#include <span>
#include <type_traits>
#include <utility>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"

#include "uchen/math/matrix_iterator.h"

namespace uchen::math {

template <size_t R, size_t C, bool RowWise, typename Base>
class Matrix;

namespace impl {

template <size_t S>
class ReadOnlyData {
 public:
  static constexpr bool Writable = false;
  explicit ReadOnlyData(std::span<const float, S> data) : data_(data) {}

 protected:
  std::span<const float, S> data_;
};

template <size_t S>
class InlineData {
 public:
  static constexpr bool Writable = true;
  InlineData() = default;
  explicit InlineData(std::array<float, S> data) : data_(std::move(data)) {}

 protected:
  std::array<float, S> data_;
};

template <size_t IR, size_t ICWR, size_t WC, bool ID, bool WD, bool OD,
          typename IS, typename WS, typename OS>
  requires OS::Writable
void Mul(const math::Matrix<IR, ICWR, ID, IS>& inputs,
         const math::Matrix<ICWR, WC, WD, WS>& weights,
         math::Matrix<IR, WC, OD, OS>& output) {
  output = inputs * weights;
}

template <size_t IR, size_t ICWR, size_t WC, bool ID, bool WD, typename IS,
          typename WS>
class MultiplicationResult {
 public:
  MultiplicationResult(const Matrix<IR, ICWR, ID, IS>& a,
                       const Matrix<ICWR, WC, WD, WS>& b)
      : a_(&a), b_(&b) {}

  const Matrix<IR, ICWR, ID, IS>* a_;
  const Matrix<ICWR, WC, WD, WS>* b_;
};

// Performance critical, needs to be inlined. Keep in header...
inline float DotProduct(details::StridedIterator row,
                        details::StridedIterator col, size_t items) {
  // Hardcoded, might be changed in the future.
  constexpr size_t SuperscalarStride = 8;
  size_t Split = items - items % SuperscalarStride;
  std::array<float, SuperscalarStride> sum = {};
  for (size_t c = 0; c < Split; c += SuperscalarStride) {
    for (size_t i = 0; i < SuperscalarStride; ++i) {
      sum[i] += *row++ * *col++;
    }
  }
  for (size_t c = Split; c < items; ++c) {
    sum[0] += *row++ * *col++;
  }
  for (size_t i = 1; i < SuperscalarStride; ++i) {
    sum[0] += sum[i];
  }
  return sum[0];
}

template <size_t R, size_t C, bool RW>
constexpr std::array<float, R * C> FlattenInitializer(
    std::initializer_list<std::array<float, C>> init) {
  std::array<float, R * C> result;
  std::fill(result.begin(), result.end(), 0);
  if constexpr (RW) {
    size_t r = 0;
    for (const std::array<float, C>& row : init) {
      std::copy(row.begin(), row.end(), result.begin() + (r * C));
      if (++r == R) {
        break;
      }
    }
  } else {
    size_t r = 0;
    for (const std::array<float, C>& row : init) {
      for (size_t i = 0; i < C; ++i) {
        result[r * C + i] = row[i];
      }
      if (++r == R) {
        break;
      }
    }
  }
  return result;
}

}  // namespace impl

template <size_t R, size_t C, bool RowWise, typename Base>
class Matrix final : private Base {
 public:
  class Iterator {
   public:
    explicit Iterator(size_t pos, const Matrix* matrix)
        : pos_(pos), matrix_(matrix) {}
    bool operator==(Iterator it) const { return it.pos_ == pos_; }

    Iterator operator++() {
      pos_ += 1;
      return *this;
    }

    float operator*() const { return matrix_->data(pos_ / C, pos_ % C); }

   private:
    size_t pos_;
    const Matrix* matrix_;
  };
  using value_type = float;

  Matrix() = default;

  template <bool W = Base::Writable, typename E = std::enable_if_t<W, void>>
  Matrix(std::initializer_list<std::array<float, C>> init)
      : Base(impl::FlattenInitializer<R, C, RowWise>(std::move(init))) {}

  explicit Matrix(std::span<const float> data)
      : Base(data.template first<C * R>()) {}

  template <bool W = Base::Writable>
  explicit Matrix(std::enable_if_t<W, std::array<float, C * R>> data)
      : Base(data) {}

  template <size_t ICWR, bool ID, bool WD, typename IS, typename WS>
  Matrix(impl::MultiplicationResult<R, ICWR, C, ID, WD, IS, WS>&& result) {
    for (size_t row = 0; row < R; ++row) {
      for (size_t column = 0; column < C; ++column) {
        data(row, column) = impl::DotProduct(result.a_->Row(row),
                                             result.b_->Column(column), ICWR);
      }
    }
  }

  float data(size_t row, size_t col) const {
    return this->data_[FlatIndex(row, col)];
  }

  template <bool W = Base::Writable>
  std::enable_if_t<W, float&> data(size_t row, size_t col) {
    return this->data_[FlatIndex(row, col)];
  }

  Iterator begin() const { return Iterator(0, this); }

  Iterator end() const { return Iterator(R * C, this); }

  constexpr size_t columns() const { return C; }

  constexpr size_t rows() const { return R; }

  constexpr static bool fast_row_scan() { return RowWise; }
  constexpr static bool fast_column_scan() { return !RowWise; }
  constexpr static bool read_only() { return Base::Writable; }

  Matrix<C, R, !RowWise, impl::ReadOnlyData<C * R>> transposed() const {
    return Matrix<C, R, !RowWise, impl::ReadOnlyData<C * R>>(this->data_);
  }

  template <bool IR = RowWise>
  std::enable_if_t<IR, std::span<const float, C>> Row(size_t row) const {
    return std::span<const float, C>(this->data_.data() + row * C, C);
  }

  template <bool IC = !RowWise>
  std::enable_if_t<IC, std::span<const float, R>> Column(size_t column) const {
    return std::span<const float, R>(this->data_.data() + column * R, R);
  }

  template <bool D2, typename T>
  bool operator==(const Matrix<R, C, D2, T>& another) const {
    const float* __restrict__ p = this->data_.data();
    if constexpr (RowWise) {
      for (size_t r = 0; r < R; ++r) {
        for (size_t c = 0; c < C; ++c) {
          if (*p++ != another.data(r, c)) {
            return false;
          }
        }
      }
    } else {
      for (size_t c = 0; c < C; ++c) {
        for (size_t r = 0; r < R; ++r) {
          if (*p++ != another.data(r, c)) {
            return false;
          }
        }
      }
    }
    return true;
  }

  operator std::span<const float, R * C>() const { return this->data_; }

  details::StridedIterator Row(size_t row) const {
    if constexpr (fast_row_scan()) {
      return details::StridedIterator(this->data_.data() + C * row, 1);
    } else {
      return details::StridedIterator(this->data_.data() + row, R);
    }
  }

  details::StridedIterator Column(size_t column) const {
    if constexpr (fast_column_scan()) {
      return details::StridedIterator(this->data_.data() + R * column, 1);
    } else {
      return details::StridedIterator(this->data_.data() + column, C);
    }
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Matrix& p) {
    absl::Format(&sink, "[%ld, %ld]{", R, C);
    for (size_t r = 0; r < std::min(R, 3ul); ++r) {
      absl::Format(&sink, " {");
      for (size_t c = 0; c < std::min(C, 3ul); ++c) {
        absl::Format(&sink, "%s%g", c == 0 ? "" : ", ", p.data(r, c));
      }
      if (C > 3) {
        absl::Format(&sink, ", ...");
      }
      absl::Format(&sink, "}");
    }
    if (R > 3) {
      absl::Format(&sink, " ...");
    }
    absl::Format(&sink, " }");
  }

 private:
  static constexpr size_t FlatIndex(size_t row, size_t col) {
    if constexpr (RowWise) {
      return row * C + col;
    } else {
      return col * R + row;
    }
  }
};

template <size_t R, size_t C>
using RowMatrixView = Matrix<R, C, true, impl::ReadOnlyData<R * C>>;

template <size_t R, size_t C>
using ColumnMatrixView = Matrix<R, C, false, impl::ReadOnlyData<R * C>>;

template <size_t R, size_t C>
using RowMatrix = Matrix<R, C, true, impl::InlineData<R * C>>;

template <size_t R, size_t C>
using ColumnMatrix = Matrix<R, C, false, impl::InlineData<R * C>>;

template <size_t IR, size_t ICWR, size_t WC, bool ID, bool WD, typename IS,
          typename WS>
auto operator*(const Matrix<IR, ICWR, ID, IS>& a,
               const Matrix<ICWR, WC, WD, WS>& b) {
  return impl::MultiplicationResult(a, b);
}

}  // namespace uchen::math

namespace std {

template <size_t R, size_t C, bool RowWise, typename Base>
std::ostream& operator<<(std::ostream& os,
                         const uchen::math::Matrix<R, C, RowWise, Base>& m) {
  os << absl::StrCat(m);
  return os;
}

}  // namespace std

#endif  // UCHEN_MATH_MATRIX_H