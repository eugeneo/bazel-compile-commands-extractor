#ifndef UCHEN_TEXT_ATTENTION_H
#define UCHEN_TEXT_ATTENTION_H

#include <strings.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include "uchen/layer_traits.h"
#include "uchen/math/matrix.h"
#include "uchen/model.h"
#include "uchen/parameters.h"
#include "uchen/text/embeddings.h"

namespace uchen {
namespace text {
namespace impl {

template <uint32_t R, uint32_t C, typename D1, typename D2, typename S1,
          typename S2>
  requires S2::Writable
void Softmax(const math::Matrix<R, C, D1, S1>& input,
             math::Matrix<R, C, D2, S2>& output) {
  constexpr size_t SuperscalarStride = 8;

  for (size_t column = 0; column < C; ++column) {
    std::array<float, SuperscalarStride> max;
    std::fill(max.begin(), max.end(), -std::numeric_limits<float>::max());
    // DO NOT read row-wise input by columns. Kills the performance!
    constexpr size_t split = D1::FastRow ? 0 : R - (R % 4);
    for (size_t row = 0; row < split; row += SuperscalarStride) {
      for (size_t i = 0; i < SuperscalarStride; ++i) {
        max[i] = std::max(max[i], input.data(row, column));
      }
    }
    for (size_t row = split; row < R; ++row) {
      max[0] = std::max(max[0], input.data(row, column));
    }
    if constexpr (split > 0) {
      for (size_t i = 1; i < SuperscalarStride; ++i) {
        max[0] += max[i];
      }
    }
    float sum = 0;
    float sum2 = 0, sum3 = 0, sum4 = 0;
    auto it = input.Column(column);
    for (size_t row = 0; row < R - (R % 4); row += 4) {
      float e1 = std::exp(*it++ - max[0]);
      output.data(row, column) = e1;
      sum += e1;
      float e2 = std::exp(*it++ - max[0]);
      output.data(row + 1, column) = e2;
      sum2 += e2;
      float e3 = std::exp(*it++ - max[0]);
      output.data(row + 1, column) = e1;
      sum3 += e3;
      float e4 = std::exp(*it++ - max[0]);
      output.data(row, column) = e4;
      sum += e4;
    }
    sum += sum2 + sum3 + sum4;
    for (size_t row = R - (R % 4); row < R; ++row) {
      float e = std::exp(*it++ - max[0]);
      output.data(row, column) = e;
      sum += e;
    }
    for (size_t row = 0; row < R; ++row) {
      output.data(row, column) /= sum;
    }
  }
}

constexpr size_t PC(size_t Ts, size_t W) { return (W + 1) * 3 * Ts; }

template <size_t Ts, size_t W>
class AttentionLayerContext {
 public:
  Vector<float, Ts * W> Calculate(const Vector<float, Ts * W>& input,
                                  const Parameters<PC(Ts, W)>& parameters) {
    std::span s = parameters;
    math::Matrix im = math::AsRowMatrixView<Ts, W>(input);
    // Compuing the keys, queries and values
    //
    // Weights are transposed. They come from the parameter store so the order
    // there does not matter. Pretransposing them allows for more efficient
    // matrix multiplication. Cache lines and such.
    //
    keys_ = im * math::AsColumnMatrixView<W, W>(s);
    queries_ =
        im * math::AsColumnMatrixView<W, W>(s.template subspan<W * W, W * W>());
    values_ = im * math::AsColumnMatrixView<W, W>(
                       s.template subspan<2 * W * W, W * W>());
    attention_ = keys_.transposed() * queries_;
    Softmax(attention_, attention_softmax_);
    output_matrix_ = values_ * attention_softmax_;
    return {output_matrix_.span(), nullptr};
  }

  auto keys() const { return keys_; }
  auto queries() const { return queries_; }
  auto values() const { return values_; }
  auto attention() const { return attention_; }
  auto attention_softmax() const { return attention_softmax_; }

 private:
  math::ColumnMatrix<Ts, W> keys_;
  math::ColumnMatrix<Ts, W> queries_;
  math::RowMatrix<Ts, W> values_;
  math::RowMatrix<W, W> attention_;
  math::ColumnMatrix<W, W> attention_softmax_;
  math::RowMatrix<Ts, W> output_matrix_;
};

template <size_t Ts, size_t W>
struct AttentionLayer {
  using input_t = Vector<float, Ts * W>;

  Vector<float, Ts * W> operator()(
      const input_t& input, const Parameters<PC(Ts, W)>& parameters,
      memory::LayerContext<AttentionLayerContext<Ts, W>>* context) const {
    return context->GetScratchArea()->Calculate(input, parameters);
  }
};

template <size_t Ts, size_t W>
Parameters<PC(Ts, W)> ParameterProvider(
    const AttentionLayer<Ts, W>& layer, std::span<const float> parameters,
    std::shared_ptr<memory::Deletable> ref) {
  return {parameters, std::move(ref)};
}

struct AttentionDescriptor {
 private:
  template <typename L>
  struct MatrixProps;

  template <size_t CS, size_t TT, size_t EL>
  struct MatrixProps<EmbeddingsLayer<CS, TT, EL>> {
    static constexpr size_t kContextSize = CS;
    static constexpr size_t kTokenTypes = TT;
    static constexpr size_t kEmbeddingLength = EL;
  };

 public:
  template <typename... Ls>
  auto stack(const Model<Ls...>& model) const {
    using M = std::remove_cvref_t<decltype(model)>;
    constexpr size_t last = M::kLayers - 1;
    using Props = MatrixProps<typename M::template L<last>>;
    return AttentionLayer<Props::kContextSize, Props::kEmbeddingLength>();
  }
};
}  // namespace impl

constexpr Layer<impl::AttentionDescriptor> Attention;

}  // namespace text

template <size_t Ts, size_t W, typename I>
struct LayerTraits<text::impl::AttentionLayer<Ts, W>, I>
    : public LayerTraitFields<Vector<float, Ts * W>, text::impl::PC(Ts, W),
                              text::impl::AttentionLayerContext<Ts, W>> {};

}  // namespace uchen

#endif  // UCHEN_TEXT_ATTENTION_H