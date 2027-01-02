// include/basalt/core/one_room.hpp - lab: LAB_ONE_ROOM=1: long-lived device memory, one request behind the other in one range a card.
// The driver gives every request above 1 MiB whole steps of 2 MiB: a start with hundreds of requests loses the room of many experts to them.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace basalt::core::one_room {

/// As cudaMalloc, on the current card. What does not fit the range comes from the driver as before.
cudaError_t take(void** p, size_t bytes);
/// As cudaFree for what take() gave. A piece of the range stays taken until the process ends: for what lives as long as the model.
cudaError_t give(void* p);

}  // namespace basalt::core::one_room
