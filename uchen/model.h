#ifndef UCHEN_STATIC_UTILS_H_
#define UCHEN_STATIC_UTILS_H_

#include <stddef.h>

#include <tuple>
#include <type_traits>
#include <utility>
#include <valarray>

#include "absl/log/check.h"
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

template <typename L, typename... Ls>
class Layer {
 public:
  template <typename... Ls2>
  auto operator|(Layer<Ls2...> model) const {
    return Layer<L, Ls..., Ls2...>();
  }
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

template <concepts::InputLayer L, typename... Ls>
class Model {
 public:
  using input_layer_t = L;
  constexpr static size_t kLayers = 1 + sizeof...(Ls);
  using output_t = typename LastLayer<L, Ls...>::type::output_t;

  constexpr explicit Model() = default;
  constexpr explicit Model(L layer) : layers_(std::move(layer)) {}
  constexpr explicit Model(const std::tuple<L>& layers)
      : layers_(std::move(layers)) {}

  auto operator()(const typename L::input_t& input,
                  const Parameters& parameters) const {
    NoopInterceptor interceptor;
    return infer(&interceptor, input, parameters);
  }

  template <typename... Ls2>
  constexpr auto operator|(Layer<Ls2...> model) const {
    return Model<L, Ls..., Ls2...>(layers_);
  }

  constexpr size_t all_parameters_count() const {
    if constexpr (sizeof...(Ls) == 0) {
      return L::parameter_count;
    } else {
      return L::parameter_count + get<1>(*this).all_parameters_count();
    }
  }

  template <typename Interceptor>
  output_t infer(Interceptor* interceptor, const typename L::input_t& input,
                 const Parameters& parameters) const {
    DCHECK_EQ(parameters.size(), all_parameters_count());
    auto result =
        L::Fn(input, parameters[std::slice(0, L::parameter_count, 1)]);
    (*interceptor)(*this, input, result);
    if constexpr (sizeof...(Ls) > 0) {
      return get<1>(*this).infer(
          interceptor, std::move(result),
          parameters[std::slice(L::parameter_count,
                                all_parameters_count() - L::parameter_count,
                                1)]);
    } else {
      return result;
    }
  }

  constexpr const std::tuple<L>& layers() const { return layers_; }

 private:
  struct NoopInterceptor {
    template <typename M, typename I, typename O>
    void operator()(const M& /* model */, I& /* input */,
                    O& /* output */) const {}
  };

  std::tuple<L> layers_;
};

template <size_t Ind, concepts::InputLayer L0, typename L1, typename... Ls>
  requires(Ind <= (sizeof...(Ls) + 1) && Ind >= 0)
auto get(Model<L0, L1, Ls...> model) {
  if constexpr (Ind == 0) {
    return model;
  } else if constexpr (sizeof...(Ls) == 0) {
    return get<Ind - 1>(Model<typename L1::template stack_t<L0>>());
  } else {
    return get<Ind - 1>(Model<typename L1::template stack_t<L0>, Ls...>());
  }
}

template <size_t Ind, concepts::InputLayer L0>
  requires(Ind == 0)
auto get(Model<L0> model) {
  return model;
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
constexpr Model SimpleInput{InputLayer<V, Elements>()};
}

}  // namespace uchen

#endif  // UCHEN_STATIC_UTILS_H_