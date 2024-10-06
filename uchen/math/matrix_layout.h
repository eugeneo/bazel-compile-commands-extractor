#ifndef UCHEN_MATH_MATRIX_LAYOUT_H
#define UCHEN_MATH_MATRIX_LAYOUT_H

#include <cstddef>
#include <span>

#include "uchen/math/matrix_iterator.h"

namespace uchen::math {

class ColumnLayout;

class Layout {
 public:
  Layout(size_t rows, size_t columns, size_t row_increment,
         size_t column_increment)
      : rows_(rows),
        columns_(columns),
        row_increment_(row_increment),
        column_increment_(column_increment) {}

  constexpr size_t columns() const { return columns_; }

  constexpr size_t rows() const { return rows_; }

  constexpr size_t FlatIndex(size_t row, size_t column) const {
    return row * row_increment_ + column * column_increment_;
  }

  details::MatrixIterator RowIterator(std::span<const float> data,
                                      size_t row) const {
    return details::MatrixIterator(&data[FlatIndex(row, 0)], column_increment_);
  }

  details::MatrixIterator ColumnIterator(std::span<const float> data,
                                         size_t column) const {
    return details::MatrixIterator(&data[FlatIndex(0, column)], row_increment_);
  }

  constexpr size_t row_increment() const { return row_increment_; }

 protected:
  size_t rows_;
  size_t columns_;
  size_t row_increment_;
  size_t column_increment_;
};

class RowLayout final : public Layout {
 public:
  using Transposed = ColumnLayout;
  static constexpr bool FastColumn = false;
  static constexpr bool FastRow = true;
  static constexpr bool ContinuosRow = true;
  static constexpr bool ContinuosColumn = false;

  template <typename L>
  static constexpr bool CanCopy = L::ContinuosRow;

  RowLayout(size_t rows, size_t columns) : Layout(rows, columns, columns, 1) {}
};

class ColumnLayout final : public Layout {
 public:
  using Transposed = RowLayout;
  static constexpr bool FastColumn = true;
  static constexpr bool FastRow = false;
  static constexpr bool ContinuosRow = false;
  static constexpr bool ContinuosColumn = true;

  template <typename L>
  static constexpr bool CanCopy = L::ContinuosColumn;

  ColumnLayout(size_t rows, size_t columns) : Layout(rows, columns, 1, rows) {}
};

}  // namespace uchen::math

#endif  // UCHEN_MATH_MATRIX_LAYOUT_H