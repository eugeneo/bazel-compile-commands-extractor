#ifndef UCHEN_TEXT_EMBEDDING_H
#define UCHEN_TEXT_EMBEDDING_H

#include <cstddef>

#include "uchen/model.h"
#include "uchen/vector.h"

namespace uchen {
namespace text {

template <size_t ContextSize, size_t TokenTypes, size_t EmbeddingLength>
struct EmbeddingsLayerImpl {
  using input_t = std::span<const uint32_t, ContextSize>;

  Vector<float, ContextSize * EmbeddingLength> operator()(
      const input_t& input,
      const Parameters<TokenTypes * EmbeddingLength>& parameters,
      memory::LayerContext<
          memory::ArrayStore<float, ContextSize * EmbeddingLength>>* context =
          nullptr) const {
    auto data_start = context->GetScratchArea()->data().begin();
    auto parameters_begin = parameters.begin();
    for (size_t i = 0; i < ContextSize; ++i) {
      uint32_t token = input[i];
      DCHECK_LT(token, TokenTypes);
      std::copy(parameters_begin + token * EmbeddingLength,
                parameters_begin + (token + 1) * EmbeddingLength,
                data_start + i * EmbeddingLength);
    }
    return Vector<float, ContextSize * EmbeddingLength>(
        context->GetScratchArea()->data());
  }
};

template <size_t CS, size_t TT, size_t EL>
absl::AnyInvocable<Parameters<TT * EL>(std::span<const float>,
                                       std::shared_ptr<memory::Deletable>)>
ParameterProvider(const text::EmbeddingsLayerImpl<CS, TT, EL>& layer) {
  return [](std::span<const float> data,
            std::shared_ptr<memory::Deletable> handle) {
    return Parameters<TT * EL>(data, std::move(handle));
  };
}

template <size_t CS, size_t TT, size_t EL>
using EmbeddingsLayer = Model<EmbeddingsLayerImpl<CS, TT, EL>>;

}  // namespace text

template <size_t CS, size_t TT, size_t EL>
struct LayerTraits<text::EmbeddingsLayerImpl<CS, TT, EL>,
                   typename text::EmbeddingsLayerImpl<CS, TT, EL>::input_t>
    : public VectorOutputLayer<Vector<float, CS * EL>, TT * EL> {};

}  // namespace uchen

#endif  // UCHEN_TEXT_EMBEDDING_H
