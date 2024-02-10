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

namespace concepts {

template <typename M>
concept InputLayer = requires(M m) {
                       typename M::input_t;
                       typename M::output_t;
                       { M::parameter_count } -> std::convertible_to<size_t>;
                       {
                         m(std::declval<typename M::input_t>())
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

  constexpr explicit Layer(
      const typename std::tuple_element_t<0, std::tuple<Ls...>>& layer)
      : descriptors_({layer}) {}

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

template <concepts::InputLayer... Ls>
class Model;

template <concepts::InputLayer... Ls>
constexpr Model<Ls...> MakeModel(const std::tuple<Ls...>& layers) {
  return Model<Ls...>(layers);
}

class BaseModel {
 public:
  virtual ~BaseModel() = default;
  virtual size_t parameters_count() const = 0;
  virtual std::valarray<float> GetParameters() const = 0;
  virtual void SetParameters(const std::valarray<float>& parameters) = 0;
};

template <concepts::InputLayer... Ls>
class Model : public BaseModel {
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

  auto operator()(const typename Model::input_t& input) const {
    return infer_layer<0>(input);
  }

  template <typename... Ls2>
  constexpr auto operator|(Layer<Ls2...> layers) const {
    auto new_layers = StackLayers<0>(
        std::get<std::tuple_size_v<decltype(layers_)> - 1>(layers_),
        layers.layers());
    return MakeModel(std::tuple_cat(layers_, new_layers));
  }

  size_t parameters_count() const override { return all_parameters_count(); }

  template <size_t Ind = 0>
  static constexpr size_t all_parameters_count() {
    if constexpr (Ind == sizeof...(Ls) - 1) {
      return L<Ind>::parameter_count;
    } else {
      return L<Ind>::parameter_count + all_parameters_count<Ind + 1>();
    }
  }

  constexpr const std::tuple<Ls...>& layers() const { return layers_; }

  void SetParameters(const std::valarray<float>& parameters) override {
    SetLayerParameters<0>(parameters, 0);
  }

  std::valarray<float> GetParameters() const override {
    std::valarray<float> parameters(0.f, all_parameters_count());
    GetLayerParameters<0>(&parameters, 0);
    return parameters;
  }

 private:
  template <size_t Ind>
  auto infer_layer(const typename L<Ind>::input_t& input) const {
    const auto& layer = std::get<Ind>(layers_);
    auto result = layer(input);
    if constexpr (Ind < sizeof...(Ls) - 1) {
      return infer_layer<Ind + 1>(result);
    } else {
      return result;
    }
  }

  template <size_t Ind>
  void SetLayerParameters(const std::valarray<float>& parameters,
                          size_t start) {
    if constexpr (Ind < sizeof...(Ls)) {
      constexpr size_t parameter_count =
          std::tuple_element_t<Ind, decltype(layers_)>::parameter_count;
      size_t next_start = start + parameter_count;
      if constexpr (parameter_count > 0) {
        DCHECK_LE(next_start, parameters.size());
        std::get<Ind>(layers_).SetParameters(
            parameters[std::slice(start, parameter_count, 1)]);
      }
      SetLayerParameters<Ind + 1>(parameters, next_start);
    }
  }

  template <size_t Ind>
  void GetLayerParameters(std::valarray<float>* parameters,
                          size_t first) const {
    if constexpr (Ind < sizeof...(Ls)) {
      constexpr size_t parameter_count =
          std::tuple_element_t<Ind, decltype(layers_)>::parameter_count;
      if constexpr (parameter_count > 0) {
        (*parameters)[std::slice(first, parameter_count, 1)] =
            std::get<Ind>(layers_).GetParameters();
      }
      GetLayerParameters<Ind + 1>(parameters, first + parameter_count);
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

  std::tuple<Ls...> layers_;
};

}  // namespace uchen

#endif  // UCHEN_STATIC_UTILS_H_