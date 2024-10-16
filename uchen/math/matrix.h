#ifndef UCHEN_MATH_MATRIX_H
#define UCHEN_MATH_MATRIX_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <ostream>
#include <span>
#include <type_traits>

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
  virtual details::MatrixIterator Column(size_t column) const = 0;
  virtual details::MatrixIterator Row(size_t row) const = 0;
  size_t Columns() const { return layout_.columns(); };
  size_t Rows() const { return layout_.columns(); }
  Layout layout() const { return layout_; }

 protected:
  Layout layout_;
};

template <typename M>
concept MatrixLike = requires(const M& r) {
  { r.Rows } -> std::convertible_to<size_t>;
  { r.Columns } -> std::convertible_to<size_t>;
  { r.data(0, 0) } -> std::convertible_to<float>;
};

template <typename M, size_t R, size_t C>
concept MatrixLikeWithSize = MatrixLike<M> && M::Rows == R && M::Columns == C;

namespace impl {

template <size_t S, bool W = false>
class DataRef {
 public:
  static constexpr bool Writable = W;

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

template <MatrixLike B, typename Op>
class ElementWiseOpAssign : public OperationResult {
 public:
  ElementWiseOpAssign(const OperationResult& a, const B& b) : a_(a), b_(b) {}

  void Apply(const MatrixForModification& dest) const override {
    a_.Apply(dest);
    std::span data = dest.data();
    Layout layout = dest.layout();
    for (size_t r = 0; r < layout.rows(); ++r) {
      for (size_t c = 0; c < layout.columns(); ++c) {
        data[layout.FlatIndex(r, c)] =
            op_(data[layout.FlatIndex(r, c)], b_.data(r, c));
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
  AnyOrderOp(const OperationResult& a, float arg2)
      : a_(a), arg2_(arg2) {}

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

template <typename A, typename B>
concept CompatibleMatrices = (A::Rows == B::Rows && A::Columns == B::Columns);

template <typename A, typename B, typename Op>
  requires CompatibleMatrices<A, B>
class StructuredElementWise final {
 public:
  constexpr static size_t Rows = A::Rows;
  constexpr static size_t Columns = A::Columns;

  StructuredElementWise(const A& a, const B& b) : a_(a), b_(b) {}

  float data(size_t row, size_t col) const {
    return op_(a_.data(row, col), b_.data(row, col));
  }

 private:
  const A& a_;
  const B& b_;
  Op op_;
};

template <typename M, typename Op>
class UnorderedElementWise {
 public:
  constexpr static size_t Rows = M::Rows;
  constexpr static size_t Columns = M::Columns;

  UnorderedElementWise(const M& m, float scalar) : m_(m), scalar_(scalar) {}

  float data(size_t row, size_t col) const {
    return op_(m_.data(row, col), scalar_);
  }

 private:
  const M& m_;
  float scalar_;
  Op op_;
};

template <size_t R, size_t C, typename L>
constexpr std::array<float, R * C> FlattenInitializer(
    std::initializer_list<std::array<float, C>> init) {
  std::array<float, R * C> result;
  std::fill(result.begin(), result.end(), 0);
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

}  // namespace impl

template <size_t R, size_t C, typename Lt, typename Base>
class Matrix final : public MatrixBase, private Base {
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
  static constexpr size_t Rows = R;
  static constexpr size_t Columns = C;
  constexpr static bool writeable() { return Base::Writable; }

  Matrix() : MatrixBase(Lt{R, C}) {}
  explicit Matrix(std::span<const float> data)
      : MatrixBase(Lt{R, C}), Base(data.template first<C * R>()) {}
  template <bool W = Base::Writable>
    requires W
  Matrix(std::initializer_list<std::array<float, C>> init)
      : MatrixBase(Lt{R, C}),
        Base(impl::FlattenInitializer<R, C, Lt>(std::move(init))) {}
  template <bool W = writeable()>
    requires W
  explicit Matrix(std::span<float> span)
      : MatrixBase(Lt{R, C}), Base(span.template first<C * R>()) {}
  template <bool W = Matrix::writeable()>
    requires W
  explicit Matrix(const std::array<float, C * R>& data)
      : MatrixBase(Lt{R, C}), Base(data) {}
  template <bool W = Matrix::writeable()>
    requires W
  Matrix(const impl::OperationResult& result) : MatrixBase(Lt{R, C}) {
    *this = result;
  }
  template <bool W = Matrix::writeable()>
    requires W
  Matrix(const MatrixLikeWithSize<R, C> auto& result) : MatrixBase(Lt{R, C}) {
    *this = result;
  }

  template <typename RL, typename B>
  Matrix& operator=(const Matrix<R, C, RL, B>& other) {
    if constexpr (Lt::template CanCopy<RL>) {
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

  Matrix& operator=(const MatrixLikeWithSize<R, C> auto& other) {
    for (size_t r = 0; r < R; ++r) {
      for (size_t c = 0; c < C; ++c) {
        data(r, c) = other.data(r, c);
      }
    }
    return *this;
  }

  template <bool W = writeable()>
    requires W
  Matrix& operator=(const impl::OperationResult& result) {
    std::fill(this->data_.begin(), this->data_.end(), 0);
    result.Apply(MatrixForModification(this->data_, layout_));
    return *this;
  }

  float data(size_t row, size_t col) const {
    return this->data_[layout_.FlatIndex(row, col)];
  }

  template <bool W = Base::Writable>
    requires W
  float& data(size_t row, size_t col) {
    return this->data_[layout_.FlatIndex(row, col)];
  }

  Iterator begin() const { return Iterator(0, this); }

  Iterator end() const { return Iterator(R * C, this); }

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
    const float* __restrict__ p = this->data_.data();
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

  details::MatrixIterator Row(size_t row) const override {
    return layout_.RowIterator(this->data_, row);
  }

  details::MatrixIterator Column(size_t column) const override {
    return layout_.ColumnIterator(this->data_, column);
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
};

template <size_t R, size_t C>
using RowMatrix = Matrix<R, C, RowMajor, impl::InlineData<R * C>>;

template <size_t R, size_t C>
using ColumnMatrix = Matrix<R, C, ColumnMajor, impl::InlineData<R * C>>;

impl::MultiplicationResult operator*(const MatrixBase& a, const MatrixBase& b);

template <typename A, typename B>
  requires impl::CompatibleMatrices<A, B>
auto operator+(const A& a, const B& b) {
  return impl::StructuredElementWise<A, B, std::plus<void>>(a, b);
}

template <typename A, typename B>
  requires impl::CompatibleMatrices<A, B>
auto operator-(const A& a, const B& b) {
  return impl::StructuredElementWise<A, B, std::minus<void>>(a, b);
}

template <MatrixLike A>
auto operator*(const A& m, float scalar) {
  return impl::UnorderedElementWise<A, std::multiplies<void>>(m, scalar);
}

template <MatrixLike A>
auto operator*(float scalar, const A& m) {
  return impl::UnorderedElementWise<A, std::multiplies<void>>(m, scalar);
}

template <MatrixLike A>
auto operator/(const A& m, float scalar) {
  return impl::UnorderedElementWise<A, std::divides<void>>(m, scalar);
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
template <size_t R, size_t C, typename L, typename Base>
std::ostream& operator<<(std::ostream& os,
                         const uchen::math::Matrix<R, C, L, Base>& m) {
  os << absl::StrCat(m);
  return os;
}

}  // namespace std

#endif  // UCHEN_MATH_MATRIX_H