#ifndef UCHEN_TEXT_EMBEDDINGS_TRAINING_H
#define UCHEN_TEXT_EMBEDDINGS_TRAINING_H

#include <cstddef>

#include "uchen/model.h"
#include "uchen/text/embeddings.h"

namespace uchen::text {

template <size_t ContextSize, size_t TokenTypes, size_t EmbeddingLength>
Vector<float, 1> ComputeGradients(
    const EmbeddingsLayerImpl<ContextSize, TokenTypes,
                              EmbeddingLength>& /* layer */,
    const typename EmbeddingsLayerImpl<ContextSize, TokenTypes,
                                       EmbeddingLength>::input_t& input,
    Vector<float, ContextSize * EmbeddingLength> output_gradients,
    const Parameters<TokenTypes * EmbeddingLength>& /* parameters */,
    std::span<float, TokenTypes * EmbeddingLength> parameter_gradients,
    const void* /* area */) {
  for (size_t i = 0; i < ContextSize; ++i) {
    for (size_t j = 0; j < EmbeddingLength; ++j) {
      parameter_gradients[input[i] * EmbeddingLength + j] +=
          output_gradients[i * EmbeddingLength + j];
    }
  }
  return {};
}

}  // namespace uchen::text

#endif  // EMBEDDINGS_TRAINING_H