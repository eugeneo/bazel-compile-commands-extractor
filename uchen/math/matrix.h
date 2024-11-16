#ifndef UCHEN_MATH_MATRIX_H
#define UCHEN_MATH_MATRIX_H

#include <sys/types.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <ostream>
#include <span>
#include <type_traits>
#include <utility>

#include "absl/log/log.h"  // IWYU pragma: keep
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"

#include "uchen/math/matrix_iterator.h"
#include "uchen/math/matrix_layout.h"

namespace uchen::math {

class MatrixForModification {
 public:
  MatrixForModification(std::span<float> data, const Layout& layout)
      : data_(data), layout_(layout) {}
  Layout layout() const { return layout_; }
  std::span<float> data() const { return data_; }

 private:
  std::span<float> data_;
  Layout layout_;
};

class MatrixBase {
 public:
  explicit MatrixBase(Layout layout) : layout_(std::move(layout)) {}
  virtual ~MatrixBase() = default;
  virtual details::MatrixIterator Column(uint32_t column) const = 0;
  virtual details::MatrixIterator Row(uint32_t row) const = 0;
  uint32_t Columns() const { return layout_.columns(); };
  uint32_t Rows() const { return layout_.columns(); }
  Layout layout() const { return layout_; }
  bool compatible_with(Layout layout) const {
    return layout_.compatible_with(layout);
  }
  virtual float data(uint32_t row, uint32_t column) const = 0;

 protected:
  Layout layout_;
};

template <typename M>
concept MatrixLike = requires(const M& r) {
  { r.Rows } -> std::convertible_to<uint32_t>;
  { r.Columns } -> std::convertible_to<uint32_t>;
  { r.Get(0, 0) } -> std::convertible_to<float>;
};

template <typename M, uint32_t R, uint32_t C>
concept MatrixLikeWithSize = MatrixLike<M> && M::Rows == R && M::Columns == C;

namespace impl {

template <size_t S, bool W = false>
class DataRef : public MatrixBase {
 public:
  static constexpr bool Writable = W;

  using Span =
      std::conditional_t<W, std::span<float, S>, std::span<const float, S>>;

  explicit DataRef(Layout layout, Span data)
      : MatrixBase(layout), data_(data) {}

 protected:
  Span data_;
};

template <size_t S>
class InlineData : public MatrixBase {
 public:
  static constexpr bool Writable = true;

  InlineData(Layout layout) : MatrixBase(layout) {}
  explicit InlineData(Layout layout, std::span<const float, S> data)
      : MatrixBase(layout) {
    std::copy(data.begin(), data.end(), data_.begin());
  }

 protected:
  std::array<float, S> data_;
};

class OperationResult {
 public:
  virtual void Apply(const MatrixForModification& dest) const = 0;
  virtual ~OperationResult() = default;
};

class MultiplicationResult : public OperationResult {
 public:
  MultiplicationResult(const MatrixBase& a, const MatrixBase& b)
      : a_(&a), b_(&b) {}

  void Apply(const MatrixForModification& dest) const override;

 private:
  const MatrixBase* a_;
  const MatrixBase* b_;
};

template <typename A, typename B>
concept CompatibleMatrices = (A::Rows == B::Rows && A::Columns == B::Columns);

template <typename M, typename Op>
class ElementWiseXScalar {
 public:
  constexpr static size_t Rows = M::Rows;
  constexpr static size_t Columns = M::Columns;

  ElementWiseXScalar(const M& m, float scalar) : m_(m), arg_(scalar) {}

  float Get(size_t row_major_index, size_t col_major_index) const {
    return op_(m_.Get(row_major_index, col_major_index), arg_);
  }

 private:
  const M& m_;
  float arg_;
  Op op_;
};

template <typename M, CompatibleMatrices<M> Arg, typename Op>
class ElementWiseXMatrix {
 public:
  constexpr static size_t Rows = M::Rows;
  constexpr static size_t Columns = M::Columns;

  ElementWiseXMatrix(const M& m, const Arg& arg) : m_(m), arg_(arg) {}

  float Get(size_t row_major_index, size_t col_major_index) const {
    return op_(m_.Get(row_major_index, col_major_index),
               arg_.Get(row_major_index, col_major_index));
  }

 private:
  const M& m_;
  const Arg& arg_;
  Op op_;
};

template <MatrixLike B, typename Op>
class ElementWiseOpAssign : public OperationResult {
 public:
  ElementWiseOpAssign(const OperationResult& a, const B& b) : a_(a), b_(b) {}

  void Apply(const MatrixForModification& dest) const override {
    a_.Apply(dest);
    std::span data = dest.data();
    Layout layout = dest.layout();
    size_t cols = layout.columns();
    size_t rows = layout.rows();
    for (size_t r = 0; r < rows; ++r) {
      for (size_t c = 0; c < cols; ++c) {
        data[layout.FlatIndex(r, c)] = op_(data[layout.FlatIndex(r, c)],
                                           b_.Get(r * cols + c, c * rows + r));
      }
    }
  }

 private:
  const OperationResult& a_;
  const B& b_;
  Op op_;
};

template <typename Op>
class AnyOrderOp final : public OperationResult {
 public:
  AnyOrderOp(const OperationResult& a, float arg2) : a_(a), arg2_(arg2) {}

  void Apply(const MatrixForModification& dest) const override {
    a_.Apply(dest);
    std::span data = dest.data();
    for (float& v : data) {
      v = op_(v, arg2_);
    }
  }

 private:
  const OperationResult& a_;
  float arg2_;
  Op op_;
};

using MmulTimesScalar = AnyOrderOp<std::multiplies<void>>;
using MmulDivScalar = AnyOrderOp<std::divides<void>>;

template <size_t R, size_t C, typename L>
constexpr std::array<float, R * C> FlattenInitializer(
    std::initializer_list<std::array<float, C>> init) {
  std::array<float, R * C> result;
  std::fill(result.begin(), result.end(), 0.f);
  if constexpr (L::ContinuosRow) {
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

template <typename T, uint32_t R, uint32_t C>
struct LayoutFunctions;

template <uint32_t R, uint32_t C>
struct LayoutFunctions<RowMajor, R, C> {
  float ColumnMajor(std::span<const float> data, size_t i) const {
    return data[(i % R) * C + i / R];
  }

  float RowMajor(std::span<const float> data, size_t i) const {
    return data[i];
  }

  void Fill(std::span<float> dest, const MatrixLikeWithSize<R, C> auto& src) {
    for (uint32_t r = 0; r < R; ++r) {
      for (uint32_t c = 0; c < C; ++c) {
        size_t row_major_index = r * C + c;
        size_t col_major_index = c * R + r;
        dest[row_major_index] = src.Get(row_major_index, col_major_index);
      }
    }
  }

  float Get(std::span<const float> data, size_t row_major_index,
            size_t /* col_major_index */) const {
    return data[row_major_index];
  }
};

template <uint32_t R, uint32_t C>
struct LayoutFunctions<ColumnMajor, R, C> {
  float ColumnMajor(std::span<const float> data, size_t i) const {
    return data[i];
  }

  float RowMajor(std::span<const float> data, size_t i) const {
    return data[(i % C) * R + i / C];
  }

  void Fill(std::span<float> dest, const MatrixLikeWithSize<R, C> auto& src) {
    for (uint32_t c = 0; c < C; ++c) {
      for (uint32_t r = 0; r < R; ++r) {
        size_t row_major_index = r * C + c;
        size_t col_major_index = c * R + r;
        dest[col_major_index] = src.Get(row_major_index, col_major_index);
      }
    }
  }

  float Get(std::span<const float> data, size_t /* row_major_index */,
            size_t col_major_index) const {
    return data[col_major_index];
  }
};

}  // namespace impl

template <uint32_t R, uint32_t C, typename Lt, typename Base>
  requires std::is_base_of_v<MatrixBase, Base>
class Matrix final : public Base {
 public:
  using value_type = float;
  static constexpr uint32_t Rows = R;
  static constexpr uint32_t Columns = C;
  constexpr static bool writeable() { return Base::Writable; }

  template <bool W = Base::Writable>
    requires W
  Matrix() : Base(Lt{R, C}) {}
  explicit Matrix(std::span<const float> data)
      : Base(Lt{R, C}, data.template first<C * R>()) {}
  template <bool W = Base::Writable>
    requires W
  Matrix(std::initializer_list<std::array<float, C>> init)
      : Base(Lt{R, C}, impl::FlattenInitializer<R, C, Lt>(std::move(init))) {}
  template <bool W = writeable()>
    requires W
  explicit Matrix(std::span<float> span)
      : Base(Lt{R, C}, span.template first<C * R>()) {}
  template <bool W = Matrix::writeable()>
    requires W
  explicit Matrix(const std::array<float, C * R>& data)
      : Base(Lt{R, C}, data) {}
  template <bool W = Matrix::writeable()>
    requires W
  Matrix(const impl::OperationResult& result) : Base(Lt{R, C}) {
    *this = result;
  }
  template <bool W = Matrix::writeable()>
    requires W
  Matrix(const MatrixLikeWithSize<R, C> auto& result) : Base(Lt{R, C}) {
    *this = result;
  }

  float Get(size_t row_major_index, size_t col_major_index) const {
    return lt_fns_.Get(this->data_, row_major_index, col_major_index);
  }

  template <bool W = writeable()>
    requires W
  Matrix& operator=(const MatrixLikeWithSize<R, C> auto& other) {
    auto fast_copy_span = fast_copy(other);
    if (fast_copy_span.has_value()) {
      std::span other_store = *fast_copy_span;
      std::copy(other_store.begin(), other_store.end(), this->data_.begin());
    } else {
      lt_fns_.Fill(this->data_, other);
    }
    return *this;
  }

  template <bool W = writeable()>
    requires W
  Matrix& operator=(const impl::OperationResult& result) {
    std::fill(this->data_.begin(), this->data_.end(), 0.f);
    result.Apply(MatrixForModification(this->data_, this->layout_));
    return *this;
  }

  float data(uint32_t row, uint32_t col) const override {
    return this->data_[this->layout_.FlatIndex(row, col)];
  }

  template <bool W = Base::Writable>
    requires W
  float& data(uint32_t row, uint32_t col) {
    return this->data_[this->layout_.FlatIndex(row, col)];
  }

  auto begin() const { return details::NewIterator(*this, 0); }

  auto end() const { return details::NewIterator(*this, R * C); }

  Matrix<C, R, typename Lt::Transposed, impl::DataRef<C * R, false>>
  transposed() const {
    return Matrix<C, R, typename Lt::Transposed, impl::DataRef<C * R, false>>(
        this->data_);
  }

  template <bool W = writeable()>
    requires W
  Matrix<C, R, typename Lt::Transposed, impl::DataRef<C * R, true>>
  transposed() {
    std::span<float> s = this->data_;
    return Matrix<C, R, typename Lt::Transposed,
                  impl::DataRef<C * R, writeable()>>(s);
  }

  template <typename L, typename T>
  bool operator==(const Matrix<R, C, L, T>& another) const {
    const float* p = this->data_.data();
    if constexpr (Lt::FastRow) {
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

  template <bool W = writeable()>
    requires W
  Matrix& operator+=(const MatrixLikeWithSize<R, C> auto& other) {
    *this = *this + other;
    return *this;
  }

  template <bool W = writeable()>
    requires W
  Matrix& operator-=(const MatrixLikeWithSize<R, C> auto& other) {
    *this = *this - other;
    return *this;
  }

  template <bool W = writeable()>
    requires W
  Matrix& operator*=(float scalar) {
    *this = *this * scalar;
    return *this;
  }

  template <bool W = writeable()>
    requires W
  Matrix& operator/=(float scalar) {
    *this = *this / scalar;
    return *this;
  }

  std::span<const float, R * C> span() const { return this->data_; }
  std::span<float, R * C> span() { return this->data_; }

  float operator[](size_t i) const { return this->data_[i]; }

  details::MatrixIterator Row(uint32_t row) const override {
    return this->layout_.RowIterator(this->data_, row);
  }

  details::MatrixIterator Column(uint32_t column) const override {
    return this->layout_.ColumnIterator(this->data_, column);
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Matrix& p) {
    absl::Format(&sink, "[%ld, %ld]{", R, C);
    for (uint32_t r = 0; r < std::min(R, 3u); ++r) {
      absl::Format(&sink, " {");
      for (uint32_t c = 0; c < std::min(C, 3u); ++c) {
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
  std::optional<std::span<float, R * C>> fast_copy(
      const MatrixLikeWithSize<R, C> auto& other) {
    return std::nullopt;
  }

  template <typename RL, typename B>
  std::optional<std::span<const float, R * C>> fast_copy(
      const Matrix<R, C, RL, B>& other) {
    if constexpr (std::is_same_v<Lt, RL>) {
      return other.span();
    } else {
      return std::nullopt;
    }
  }

  impl::LayoutFunctions<Lt, R, C> lt_fns_;
};

template <size_t R, size_t C>
using RowMatrix = Matrix<R, C, RowMajor, impl::InlineData<R * C>>;

template <size_t R, size_t C>
using ColumnMatrix = Matrix<R, C, ColumnMajor, impl::InlineData<R * C>>;

impl::MultiplicationResult operator*(const MatrixBase& a, const MatrixBase& b);

template <typename A, impl::CompatibleMatrices<A> B>
auto operator+(const A& a, const B& b) {
  return impl::ElementWiseXMatrix<A, B, std::plus<void>>(a, b);
}

template <typename A, impl::CompatibleMatrices<A> B>
auto operator-(const A& a, const B& b) {
  return impl::ElementWiseXMatrix<A, B, std::minus<void>>(a, b);
}

template <MatrixLike A>
auto operator*(const A& m, float scalar) {
  return impl::ElementWiseXScalar<A, std::multiplies<void>>(m, scalar);
}

template <MatrixLike A>
auto operator*(float scalar, const A& m) {
  return impl::ElementWiseXScalar<A, std::multiplies<void>>(m, scalar);
}

template <MatrixLike A>
auto operator/(const A& m, float scalar) {
  return impl::ElementWiseXScalar<A, std::divides<void>>(m, scalar);
}

template <MatrixLike B>
auto operator+(const impl::OperationResult& op, const B& m) {
  return impl::ElementWiseOpAssign<B, std::plus<void>>(op, m);
}

template <MatrixLike B>
auto operator-(const impl::OperationResult& op, const B& m) {
  return impl::ElementWiseOpAssign<B, std::minus<void>>(op, m);
}

template <MatrixLike B>
auto operator+(const B& m, const impl::OperationResult& op) {
  return impl::ElementWiseOpAssign<B, std::plus<void>>(op, m);
}

impl::MmulTimesScalar operator*(const impl::OperationResult& op, float m);
impl::MmulTimesScalar operator*(float m, const impl::OperationResult& op);
impl::MmulDivScalar operator/(const impl::OperationResult& op, float m);

template <size_t R, size_t C, typename Layout, typename Col>
  requires std::is_convertible_v<Col, std::span<const float>>
auto AsMatrixView(Col data) {
  constexpr bool Writable = std::is_convertible_v<Col, std::span<float>>;
  return Matrix<R, C, Layout, impl::DataRef<R * C, Writable>>(data);
}

template <size_t R, size_t C, typename Layout, size_t L>
  requires(L >= R * C)
auto AsMatrixView(std::array<float, L>& data) {
  return AsMatrixView<R, C, Layout>(std::span<float>(data));
}

template <size_t R, size_t C, typename Ar>
auto AsRowMatrixView(Ar&& data) {
  return AsMatrixView<R, C, RowMajor>(std::forward<Ar>(data));
}

template <size_t R, size_t C, typename Ar>
auto AsColumnMatrixView(Ar&& data) {
  return AsMatrixView<R, C, ColumnMajor>(std::forward<Ar>(data));
}
}  // namespace uchen::math

namespace std {

template <uint32_t R, uint32_t C, typename L, typename Base>
std::ostream& operator<<(std::ostream& os,
                         const uchen::math::Matrix<R, C, L, Base>& m) {
  os << absl::StrCat(m);
  return os;
}

}  // namespace std

#endif  // UCHEN_MATH_MATRIX_H