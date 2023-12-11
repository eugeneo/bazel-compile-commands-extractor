#ifndef UCHEN_STATIC_UTILS_H_
#define UCHEN_STATIC_UTILS_H_

#include <stddef.h>

#include <tuple>
#include <type_traits>
#include <utility>
#include <valarray>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "uchen/core.h"

namespace uchen {

using Parameters = std::valarray<float>;

namespace concepts {

template <typename M>
concept InputLayer =
    requires(M /* m */) {
      typename M::input_t;
      typename M::output_t;
      { M::parameter_count } -> std::convertible_to<size_t>;
      {
        M::Fn(std::declval<typename M::input_t>(), std::declval<Parameters>())
        } -> std::convertible_to<typename M::output_t>;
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

  constexpr explicit Layer(const std::tuple<Ls...>& layers)
      : descriptors_(layers) {}

  template <typename... Ls2>
  auto operator|(Layer<Ls2...> layers) const {
    return Layer<Ls..., Ls2...>(std::tuple_cat(descriptors_, layers.layers()));
  }

  constexpr auto layers() const { return descriptors_; }

 private:
  std::tuple<Ls...> descriptors_;
};

template <concepts::InputLayer L0, typename... Ls>
struct LastLayer {};

template <concepts::InputLayer L0, typename L1, typename... Ls>
struct LastLayer<L0, L1, Ls...> {
  using type =
      typename LastLayer<typename L1::template stack_t<L0>, Ls...>::type;
};

template <concepts::InputLayer L0, typename L1>
struct LastLayer<L0, L1> {
  using type = typename L1::template stack_t<L0>;
};

template <concepts::InputLayer L>
struct LastLayer<L> {
  using type = L;
};

template <size_t Ind, typename... Ls>
constexpr auto StackLayer(const concepts::InputLayer auto& l0,
                          const std::tuple<Ls...>& ls) {
  auto layer = std::get<Ind>(ls).stack(l0);
  if constexpr (Ind == std::tuple_size_v<std::tuple<Ls...>> - 1) {
    return std::make_tuple(layer);
  } else {
    return std::tuple_cat(std::make_tuple(layer),
                          StackLayer<Ind + 1>(layer, ls));
  }
}

template <concepts::InputLayer... Ls>
class Model;

template <concepts::InputLayer... Ls>
constexpr Model<Ls...> MakeModel(const std::tuple<Ls...>& layers) {
  return Model<Ls...>(layers);
}

template <concepts::InputLayer... Ls>
class Model {
 public:
  template <size_t I>
  using L = std::tuple_element_t<I, std::tuple<Ls...>>;
  using input_layer_t = L<0>;
  constexpr static size_t kLayers = sizeof...(Ls);
  using output_t = typename L<sizeof...(Ls) - 1>::output_t;

  constexpr explicit Model() = default;

  constexpr explicit Model(const std::tuple<Ls...>& layers)
      : layers_(std::move(layers)) {}

  auto operator()(const typename L<0>::input_t& input,
                  const Parameters& parameters) const {
    NoopInterceptor interceptor;
    return infer(&interceptor, input, parameters);
  }

  template <typename... Ls2>
  constexpr auto operator|(Layer<Ls2...> layers) const {
    auto new_layers = StackLayer<0>(
        std::get<std::tuple_size_v<decltype(layers_)> - 1>(layers_),
        layers.layers());
    return MakeModel(std::tuple_cat(layers_, new_layers));
  }

  constexpr size_t all_parameters_count() const { return ParameterCount<0>(); }

  template <typename Interceptor>
  output_t infer(Interceptor* interceptor, const typename L<0>::input_t& input,
                 const Parameters& parameters) const {
    DCHECK_EQ(parameters.size(), all_parameters_count());
    return infer_layer<0>(interceptor, input, parameters);
  }

  constexpr const std::tuple<Ls...>& layers() const { return layers_; }

 private:
  struct NoopInterceptor {
    template <typename M, typename I>
    void operator()(const M& /* model */, I& /* input */) const {}
  };

  template <size_t Ind>
  auto infer_layer(auto* interceptor, const typename L<Ind>::input_t& input,
                   const Parameters& parameters) const {
    (*interceptor)(std::get<Ind>(layers_), input);
    size_t pars = L<Ind>::parameter_count;
    auto result = L<Ind>::Fn(input, parameters[std::slice(0, pars, 1)]);
    if constexpr (Ind < std::tuple_size_v<decltype(layers_)> - 1) {
      return infer_layer<Ind + 1>(
          interceptor, std::move(result),
          parameters[std::slice(pars, parameters.size() - pars, 1)]);
    } else {
      return result;
    }
  }

  template <size_t Ind>
  constexpr size_t ParameterCount() const {
    if constexpr (Ind == std::tuple_size_v<decltype(layers_)> - 1) {
      return L<Ind>::parameter_count;
    } else {
      return L<Ind>::parameter_count + ParameterCount<Ind + 1>();
    }
  }

  std::tuple<Ls...> layers_;
};

template <concepts::Arithmetic V, size_t Elements>
struct InputLayer {
  using input_t = std::valarray<V>;
  using output_t = Vector<V, Elements>;
  constexpr static size_t parameter_count = 0;

  constexpr InputLayer() {}

  static output_t Fn(const input_t& inputs,
                     const std::valarray<float>& /* parameters */) {
    return Vector<V, Elements>(inputs);
  }
};

namespace layers {
template <concepts::Arithmetic V, size_t Elements>
constexpr Model SimpleInput{std::make_tuple(InputLayer<V, Elements>())};
}

}  // namespace uchen

#endif  // UCHEN_STATIC_UTILS_H_