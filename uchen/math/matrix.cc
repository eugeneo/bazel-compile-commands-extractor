#include "uchen/math/matrix.h"

#include <array>
#include <cstddef>
#include <span>

#include "absl/log/log.h"  // IWYU pragma: keep

#include "uchen/math/matrix_iterator.h"
#include "uchen/math/matrix_layout.h"

namespace uchen::math {
namespace impl {
namespace {

template <typename It1, typename It2>
class Product {
 public:
  static constexpr size_t Sss = 8;

  Product(It1 row, It2 col) : row_(row), col_(col) {}

  template <size_t Loop = 512>
  float InnerLoop(size_t remaining) {
    if constexpr (Loop >= Sss) {
      static_assert((Loop % Sss) == 0);
      for (; remaining >= Loop; remaining -= Loop) {
        for (size_t k = 0; k < Loop / Sss; ++k) {
          for (size_t j = 0; j < Sss; ++j) {
            sums[j] += *row_++ * *col_++;
          }
        }
      }
      return InnerLoop<Loop / 4>(remaining);
    } else {
      float s = 0;
      for (; remaining > 0; --remaining) {
        s += *row_++ * *col_++;
      }
      for (float ss : sums) {
        s += ss;
      }
      return s;
    }
  }

 private:
  std::array<float, Sss> sums = {};
  It1 row_;
  It2 col_;
};

float DotProduct(details::MatrixIterator row, details::MatrixIterator col,
                 size_t items) {
  bool direct_row = row.stride() == 1;
  bool direct_column = col.stride() == 1;
  if (direct_row && direct_column) {
    return Product(row.ptr(), col.ptr()).InnerLoop(items);
  } else if (direct_row) {
    return Product(row.ptr(), col).InnerLoop(items);
  } else {
    return Product(row, col).InnerLoop(items);
  }
}

void fmadd(const Layout& layout, const size_t column, float* __restrict__ data,
           const float* __restrict__ acol, const float m) {
  size_t row = layout.rows();
  // while (row > 16) {
  //   const size_t r = layout.rows() - row;
  //   for (size_t i = 0; i < 16; ++i) {
  //     data[layout.FlatIndex(r + i, column)] += (*acol++) * m;
  //   }
  //   row -= 64;
  // }
  for (; row > 0; --row) {
    data[layout.FlatIndex(layout.rows() - row, column)] += (*acol++) * m;
  }
}

}  // namespace

void MultiplicationResult::Apply(
    const MatrixForModification& destination) const {
  const Layout layout = destination.layout();
  float* __restrict__ data = destination.data().data();
  if (a_->Columns() > 1 && a_->layout().row_increment() == 1) {
    Layout l = destination.layout();
    for (size_t column = 0; column < l.columns(); ++column) {
      auto b_col = b_->Column(column);
      for (size_t s = 0; s < a_->Columns(); ++s) {
        float f = *b_col;
        b_col++;
        fmadd(layout, column, data, a_->Column(s).ptr(), f);
      }
    }
  } else if (layout.row_increment() == 1) {
    for (size_t row = 0; row < layout.rows(); ++row) {
      for (size_t column = 0; column < layout.columns(); ++column) {
        data[layout.FlatIndex(row, column)] =
            impl::DotProduct(a_->Row(row), b_->Column(column), a_->Columns());
      }
    }
  } else {
    for (size_t column = 0; column < layout.columns(); ++column) {
      for (size_t row = 0; row < layout.rows(); ++row) {
        data[layout.FlatIndex(row, column)] =
            impl::DotProduct(a_->Row(row), b_->Column(column), a_->Columns());
      }
    }
  }
}
}  // namespace impl

impl::MultiplicationResult operator*(const MatrixBase& a, const MatrixBase& b) {
  return impl::MultiplicationResult(a, b);
}

impl::MmulTimesScalar operator*(const impl::OperationResult& op, float m) {
  return impl::MmulTimesScalar(op, m);
}

impl::MmulTimesScalar operator*(float m, const impl::OperationResult& op) {
  return impl::MmulTimesScalar(op, m);
}

impl::MmulDivScalar operator/(const impl::OperationResult& op, float m) {
  return impl::MmulDivScalar(op, m);
}

}  // namespace uchen::math