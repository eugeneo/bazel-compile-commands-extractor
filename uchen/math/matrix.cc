#include "uchen/math/matrix.h"

#include <array>
#include <cstddef>
#include <span>

#include "absl/log/log.h"  // IWYU pragma: keep

#include "uchen/math/matrix_iterator.h"
#include "uchen/math/matrix_layout.h"

namespace uchen::math::impl {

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
}  // namespace
void Multiply(std::span<float> data, const RowLayout& layout,
              const MatrixBase* a, const MatrixBase* b) {
  for (size_t column = 0; column < b->Columns(); ++column) {
    for (size_t row = 0; row < a->Rows(); ++row) {
      data[layout.FlatIndex(row, column)] =
          impl::DotProduct(a->Row(row), b->Column(column), a->Columns());
    }
  }
}

void Multiply(std::span<float> data, const ColumnLayout& layout,
              const MatrixBase* a, const MatrixBase* b) {
  for (size_t column = 0; column < b->Columns(); ++column) {
    for (size_t row = 0; row < a->Rows(); ++row) {
      data[layout.FlatIndex(row, column)] =
          impl::DotProduct(a->Row(row), b->Column(column), a->Columns());
    }
  }
}

// }  // namespace

void MultiplicationResult::Apply(
    const MatrixForModification& destination) const {
  Layout layout = destination.layout();
  std::span data = destination.data();
  if (layout.row_increment() == 1) {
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

}  // namespace uchen::math::impl