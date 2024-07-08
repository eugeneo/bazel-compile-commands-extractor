#ifndef UCHEN_MEMORY_H
#define UCHEN_MEMORY_H

#include <cstddef>
#include <memory>
#include <type_traits>

#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"

namespace uchen {
namespace memory {

// Only purpose is to return in unique or shared pointers so the memory does not
// get prematurely reclaimed.
class Deletable {
 public:
  virtual ~Deletable() = default;
};

template <typename V>
class DeletableHandle : public Deletable {
 public:
  virtual V* get() = 0;
  virtual const V* get() const = 0;
};

template <typename ScratchSpace>
class LayerContext {
 public:
  virtual ~LayerContext() = default;
  virtual ScratchSpace* GetScratchArea() = 0;
};

template <typename Model, typename Input>
struct Context {
 private:
  template <size_t I>
  struct LayerFn {
    using type = absl::AnyInvocable<
        typename Model::template Traits<I>::scratch_area_t*()>;
  };

  template <size_t... Ls>
  static auto Init(std::index_sequence<Ls...> indexes) {
    return std::tuple<typename LayerFn<Ls>::type...>();
  }

 protected:
  using vtable_t = decltype(Init(std::make_index_sequence<Model::kLayers>()));

 public:
  virtual vtable_t& GetLayerArenas() = 0;
};

}  // namespace memory

template <typename Context, typename Target>
struct ConcreteType {
  using type = Target;
};

}  // namespace uchen

#endif  // UCHEN_MEMORY_H