#ifndef UCHEN_MEMORY_H
#define UCHEN_MEMORY_H

#include <cstddef>
#include <memory>
#include <type_traits>

#include "absl/log/check.h"
#include "absl/log/log.h"

namespace uchen::memory {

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

template <typename V>
class NonOwningHandle final : public memory::DeletableHandle<V> {
 public:
  explicit NonOwningHandle(V* v) : v_(v) {}
  V* get() override { return v_; }
  const V* get() const override { return v_; }

 private:
  V* v_;
};

template <typename V>
class DeletableHolder final : public DeletableHandle<V> {
 public:
  V* get() override { return &value_; }
  const V* get() const override { return &value_; }

 private:
  V value_;
};

template <typename ScratchSpace>
  requires std::is_trivial_v<ScratchSpace>
class LayerContext {
 public:
  virtual ~LayerContext() = default;
  virtual ScratchSpace* GetScratchSpace() = 0;
};

struct EmptyArena {};

}  // namespace uchen::memory

#endif  // UCHEN_MEMORY_H