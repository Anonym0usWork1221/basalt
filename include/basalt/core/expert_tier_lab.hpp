// include/basalt/core/expert_tier_lab.hpp - lab: the small records the expert tier (expert_tier.hpp) keeps beside its lookups: reads ahead, wishes, guest places.
#pragma once

#include "basalt/core/lab_queue_reads.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::core {

/// One read behind the decode or ahead of a layer; the expert gets its place when it landed.
struct LabLater {
    LabQueueReads::Job job;
    int layer = -1, expert = -1;
    int32_t slot = -1;
    bool by_map = false;   ///< a learned map named it (LAB_FORESEE)
};

/// LAB_HOT: an expert the routing wanted and the lossy rule left out.
struct LabWish {
    int layer = -1, expert = -1;
};

/// LAB_GUESTS: a guest place of the card: whose bytes it holds, for which token, and the event behind its copy.
struct LabGuest {
    int layer = -1, expert = -1;
    uint64_t token = 0;
    cudaEvent_t in = nullptr;
};

}  // namespace basalt::core
