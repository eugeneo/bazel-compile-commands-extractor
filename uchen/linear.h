#ifndef UCHEN_LINEAR_H
#define UCHEN_LINEAR_H

#include <stddef.h>

#include <memory>

#include "model.h"
#include "uchen/layer_traits.h"
#include "uchen/memory.h"
#include "uchen/parameters.h"
#include "uchen/vector.h"

namespace uchen {

template <typename Input, size_t Outputs>
  requires(Outputs > 0)
struct Linear {
  using input_t = Input;

  Vector<typename Input::value_type, Outputs> operator()(
      const input_t& inputs,
      const Parameters<(Input::elements + 1) * Outputs>& parameters,
      memory::LayerContext<
          memory::ArrayStore<typename Input::value_type, Outputs>>* context =
          nullptr) const {
    std::span<typename Input::value_type> data;
    std::unique_ptr<memory::Deletable> store;
    if (context == nullptr) {
      auto s = memory::ArrayStore<typename Input::value_type,
                                  Outputs>::NewInstance();
      data = s->data();
      store = std::move(s);
    } else {
      data = context->GetScratchArea()->data();
    }
    Mul<input_t::elements>(inputs.data(), parameters.data(), data.data());
    return Vector<typename Input::value_type, Outputs>(
        data.template first<Outputs>(), std::move(store));
  }

 private:
  template <size_t Is>
  void Mul(std::span<const typename input_t::value_type, Is> inputs,
           const float* __restrict p,
           typename input_t::value_type* __restrict outputs) const {
    for (size_t i = 0; i < Outputs; ++i) {
      outputs[i] = static_cast<typename input_t::value_type>(*p++);
    }
    for (size_t i = 0; i < Is; ++i) {
      for (size_t j = 0; j < Outputs; ++j) {
        outputs[j] +=
            static_cast<typename input_t::value_type>((*p++) * inputs[i]);
      }
    }
  }
};

template <typename I, size_t O>
absl::AnyInvocable<Parameters<(I::elements + 1) * O>(
    std::span<const float>, std::shared_ptr<memory::Deletable>)>
ParameterProvider(const Linear<I, O>& layer) {
  return [](std::span<const float> data,
            std::shared_ptr<memory::Deletable> handle) {
    return Parameters<(I::elements + 1) * O>(data, std::move(handle));
  };
}

template <size_t Outputs>
struct LinearLayerDesc {
  template <typename Model>
  constexpr auto stack(const Model& /* il */) const {
    return Linear<typename Model::output_t, Outputs>();
  }
};

namespace layers {
template <size_t Outputs>
inline constexpr Layer<LinearLayerDesc<Outputs>> Linear;

}  // namespace layers

template <typename Input, size_t Outputs>
struct LayerTraits<Linear<Input, Outputs>, Input>
    : public VectorOutputLayer<Vector<typename Input::value_type, Outputs>,
                               (Input::elements + 1) * Outputs> {};

}  // namespace uchen

#endif  // UCHEN_LINEAR_H