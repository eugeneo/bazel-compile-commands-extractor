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

template <size_t S, bool W = false>
class DataRef {
 public:
  static constexpr bool Writable = W;
  static constexpr bool Continuos = true;

  using Span =
      std::conditional_t<W, std::span<float, S>, std::span<const float, S>>;

  explicit DataRef(Span data) : data_(data) {}

 protected:
  Span data_;
};

template <size_t S>
class InlineData {
 public:
  static constexpr bool Writable = true;
  static constexpr bool Continuos = true;

  InlineData() = default;
  InlineData(std::initializer_list<float> init) : data_() {
    std::copy(init.begin(), init.size() <= S ? init.end() : init.begin() + S,
              data_.begin());
  }
  explicit InlineData(std::array<float, S> data) : data_(std::move(data)) {}
  explicit InlineData(std::span<const float, S> data) {
    std::copy(data.begin(), data.end(), data_.begin());
  }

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
    using difference_type = std::ptrdiff_t;
    using value_type = int;

    explicit Iterator(size_t pos, const Matrix* matrix)
        : pos_(pos), matrix_(matrix) {}

    bool operator==(const Iterator& it) const { return it.pos_ == pos_; }

    Iterator& operator++() {
      pos_ += 1;
      return *this;
    }

    Iterator operator++(int) {
      Iterator res = &this;
      pos_ += 1;
      return this;
    }

    float operator*() const { return matrix_->data(pos_ / C, pos_ % C); }

   private:
    size_t pos_;
    const Matrix* matrix_;
  };
  using value_type = float;
  constexpr static bool writeable() { return Base::Writable; }

  Matrix() = default;

  template <bool W = Base::Writable, typename E = std::enable_if_t<W, void>>
  Matrix(std::initializer_list<std::array<float, C>> init)
      : Base(impl::FlattenInitializer<R, C, RowWise>(std::move(init))) {}

  template <bool B = writeable()>
  explicit Matrix(std::enable_if_t<B, std::span<float>> span)
      : Base(span.template first<C * R>()) {}

  explicit Matrix(std::span<const float> data)
      : Base(data.template first<C * R>()) {}
  explicit Matrix(const float* data)
      : Base(std::span<const float, C * R>(data, C * R)) {}

  template <bool D, typename S>
  Matrix(const Matrix<R, C, D, S>& other) {
    *this = other;
  }

  template <bool W = Matrix::writeable()>
  explicit Matrix(std::enable_if_t<W, std::array<float, C * R>> data)
      : Base(data) {}

  template <size_t ICWR, bool ID, bool WD, typename IS, typename WS>
  Matrix(const impl::MultiplicationResult<R, ICWR, C, ID, WD, IS, WS>& result) {
    for (size_t row = 0; row < R; ++row) {
      for (size_t column = 0; column < C; ++column) {
        data(row, column) = impl::DotProduct(result.a_->Row(row),
                                             result.b_->Column(column), ICWR);
      }
    }
  }

  template <bool RWise, typename B>
  Matrix& operator=(const Matrix<R, C, RWise, B>& other) {
    if constexpr (Base::Continuos && B::Continuos && RowWise == RWise) {
      std::span other_store = other.span();
      std::copy(other_store.begin(), other_store.end(), this->data_.begin());
    } else {
      for (size_t r = 0; r < R; ++r) {
        for (size_t c = 0; c < C; ++c) {
          data(r, c) = other.data(r, c);
        }
      }
    }
    return *this;
  }

  template <size_t P>
  size_t mul(const auto& a, const auto& b, size_t inner, size_t col) {
    for (; col + P - 1 < C; ++col) {
      std::array<float, P> multipliers;
      for (size_t i = 0; i < P; ++i) {
        multipliers[i] = b.data(inner, col + i);
      }
      for (size_t row = 0; row < R; ++row) {
        for (size_t i = 0; i < P; ++i) {
          data(row, col + i) += a.data(row, inner) * multipliers[i];
        }
      }
    }
    // LOG(INFO) << P << " " << col;
    return col;
  }

  template <size_t ICWR, bool ID, bool WD, typename IS, typename WS>
  Matrix& operator=(
      const impl::MultiplicationResult<R, ICWR, C, ID, WD, IS, WS>& result) {
    const auto& a = *result.a_;
    const auto& b = *result.b_;
    if constexpr (std::remove_cvref_t<decltype(a)>::fast_column_scan() &&
                  fast_column_scan()) {
      std::fill(this->data_.begin(), this->data_.end(), 0);
      for (size_t inner = 0; inner < ICWR; ++inner) {
        size_t col = 0;
        if constexpr (fast_row_scan()) {
          // col = mul<16>(a, b, inner, col);
          col = mul<8>(a, b, inner, col);
          col = mul<4>(a, b, inner, col);
        }
        mul<1>(a, b, inner, col);
      }
    } else {
      for (size_t row = 0; row < R; ++row) {
        for (size_t column = 0; column < C; ++column) {
          data(row, column) =
              impl::DotProduct(a.Row(row), b.Column(column), ICWR);
        }
      }
    }
    return *this;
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

  constexpr static bool fast_row_scan() { return RowWise || C == 1 || R == 1; }
  constexpr static bool fast_column_scan() {
    return !RowWise || R == 1 || C == 1;
  }

  Matrix<C, R, !RowWise, impl::DataRef<C * R, false>> transposed() const {
    return Matrix<C, R, !RowWise, impl::DataRef<C * R, false>>(this->data_);
  }

  Matrix<C, R, !RowWise, impl::DataRef<C * R, writeable()>> transposed() {
    std::conditional_t<writeable(), std::span<float>, std::span<const float>>
        s = this->data_;
    return Matrix<C, R, !RowWise, impl::DataRef<C * R, writeable()>>(s);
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

  template <bool D, typename S>
  Matrix& operator+=(const Matrix<R, C, D, S>& other) {
    for (size_t row = 0; row < R; ++row) {
      for (size_t column = 0; column < C; ++column) {
        data(row, column) += other.data(row, column);
      }
    }
    return *this;
  }

  std::span<const float, R * C> span() const { return this->data_; }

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
using RowMatrix = Matrix<R, C, true, impl::InlineData<R * C>>;

template <size_t R, size_t C>
using ColumnMatrix = Matrix<R, C, false, impl::InlineData<R * C>>;

template <size_t IR, size_t ICWR, size_t WC, bool ID, bool WD, typename IS,
          typename WS>
auto operator*(const Matrix<IR, ICWR, ID, IS>& a,
               const Matrix<ICWR, WC, WD, WS>& b) {
  return impl::MultiplicationResult(a, b);
}

template <size_t R, size_t C, bool RowWise, typename Col>
  requires std::is_convertible_v<Col, std::span<const float>>
auto AsMatrixView(Col data) {
  constexpr bool Writable = std::is_convertible_v<Col, std::span<float>>;
  return Matrix<R, C, RowWise, impl::DataRef<R * C, Writable>>(data);
}

template <size_t R, size_t C, bool RowWise, size_t L>
  requires(L >= R * C)
auto AsMatrixView(std::array<float, L>& data) {
  return AsMatrixView<R, C, RowWise>(std::span<float>(data));
}

template <size_t R, size_t C, typename Ar>
auto AsRowMatrixView(Ar&& data) {
  return AsMatrixView<R, C, true>(std::forward<Ar>(data));
}

template <size_t R, size_t C, typename Ar>
auto AsColumnMatrixView(Ar&& data) {
  return AsMatrixView<R, C, false>(std::forward<Ar>(data));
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