#ifndef UCHEN_STATIC_UTILS_H_
#define UCHEN_STATIC_UTILS_H_

#include <stddef.h>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>
#include <valarray>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "uchen/core.h"

namespace uchen {

namespace concepts {

template <typename M>
concept InputLayer = requires(M m) {
                       typename M::input_t;
                       typename M::output_t;
                       { M::parameter_count } -> std::convertible_to<size_t>;
                     };

}  // namespace concepts

template <typename Layer>
struct LayerTraits {
  static constexpr size_t outputs = Layer::output_t::elements;
};

template <typename... Ls>
class Layer {
 public:
 public:
  constexpr explicit Layer() : descriptors_(Ls()...) {}

  constexpr explicit Layer(
      const typename std::tuple_element_t<0, std::tuple<Ls...>>& layer)
      : descriptors_({layer}) {}

  constexpr explicit Layer(const std::tuple<Ls...>& layers)
      : descriptors_(layers) {}

  template <typename... Ls2>
  constexpr auto operator|(Layer<Ls2...> layers) const {
    return Layer<Ls..., Ls2...>(std::tuple_cat(descriptors_, layers.layers()));
  }

  constexpr auto layers() const { return descriptors_; }

 private:
  std::tuple<Ls...> descriptors_;
};

template <concepts::InputLayer... Ls>
class Model;

template <concepts::InputLayer... Ls>
constexpr Model<Ls...> MakeModel(const std::tuple<Ls...>& layers) {
  return Model<Ls...>(layers);
}

template <concepts::InputLayer... Ls>
class Model {
 public:
  using layers_t = std::tuple<Ls...>;
  template <size_t I>
  using L = std::tuple_element_t<I, layers_t>;
  constexpr static size_t kLayers = sizeof...(Ls);
  using input_t = typename L<0>::input_t;
  using output_t = typename L<sizeof...(Ls) - 1>::output_t;

  constexpr explicit Model() = default;

  constexpr explicit Model(std::tuple<Ls...> layers)
      : layers_(std::move(layers)) {}

  template <size_t Ind = 0>
  static constexpr size_t all_parameters_count() {
    if constexpr (Ind == sizeof...(Ls) - 1) {
      return L<Ind>::parameter_count;
    } else {
      return L<Ind>::parameter_count + all_parameters_count<Ind + 1>();
    }
  }

  auto operator()(const typename Model::input_t& input,
                  const ModelParameters<Model>& parameters) const {
    return infer_layer<0>(input, parameters);
  }

  template <typename... Ls2>
  constexpr auto operator|(Layer<Ls2...> layers) const {
    auto new_layers = StackLayers<0>(
        std::get<std::tuple_size_v<decltype(layers_)> - 1>(layers_),
        layers.layers());
    return MakeModel(std::tuple_cat(layers_, new_layers));
  }

  constexpr const std::tuple<Ls...>& layers() const { return layers_; }

  template <size_t Ind>
  constexpr auto& layer() const {
    return std::get<Ind>(layers_);
  }

 private:
  template <size_t Ind>
  auto infer_layer(const typename L<Ind>::input_t& input,
                   const ModelParameters<Model>& parameters) const {
    if constexpr (Ind < sizeof...(Ls) - 1) {
      return infer_layer<Ind + 1>(
          call_layer<Ind>(input, parameters.template layer_parameters<Ind>()),
          parameters);
    } else {
      return call_layer<Ind>(input,
                             parameters.template layer_parameters<Ind>());
    }
  }

  template <size_t Ind, typename... Ls2>
  constexpr auto StackLayers(const concepts::InputLayer auto& l0,
                             const std::tuple<Ls2...>& ls) const {
    auto layer = std::get<Ind>(ls).stack(l0);
    if constexpr (Ind == std::tuple_size_v<std::tuple<Ls2...>> - 1) {
      return std::make_tuple(layer);
    } else {
      return std::tuple_cat(std::make_tuple(layer),
                            StackLayers<Ind + 1>(layer, ls));
    }
  }

  template <size_t Ind>
  auto call_layer(const typename L<Ind>::input_t& input,
                  const Parameters<L<Ind>::parameter_count>& parameters) const {
    const auto& layer = std::get<Ind>(layers_);
    if constexpr (L<Ind>::parameter_count > 0) {
      return layer(input, parameters);
    } else {
      return layer(input);
    }
  }

  std::tuple<Ls...> layers_;
};

}  // namespace uchen

#endif  // UCHEN_STATIC_UTILS_H_