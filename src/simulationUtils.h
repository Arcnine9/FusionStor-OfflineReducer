#ifndef __SIMULATION_UTILS_H__
#define __SIMULATION_UTILS_H__

#include <string>
#include <cstdint>

using std::string;

#define PAGE_SIZE (4096)
typedef uint64_t Addr;

inline bool isPageAligned(Addr addr) {
  return addr % PAGE_SIZE == 0;
}

inline bool isPageSized(unsigned long size) {
  return size % PAGE_SIZE == 0;
}

namespace Simulator {

enum PageLocation{ NOT_PRESENT, IN_SSD, IN_CPU, IN_GPU, NOT_KNOWN, IN_GPU_LEAST };

const std::string print_pagelocation_array [6] = {
    "Not_present", "In_ssd", "In_cpu", "In_gpu", "Not_Known", "In_gpu_least"
};

enum GPUPageTableEvcPolicy{ RANDOM, LRU, GUIDED };

enum MigPolicy{ DEEPUM, OURS };

/**
 * @brief
 */
class DataMovementHint {
  public:
    DataMovementHint(PageLocation from, PageLocation to, 
                     int issued_time, Tensor* tensor) :
        from(from), to(to), issued_time(issued_time), tensor(tensor) {
      Assert(to != NOT_KNOWN);
    }
    int event_priority() const {
      if (from == NOT_KNOWN && to == IN_GPU) return 0;  // extract
      if (from == IN_GPU  && to == IN_CPU) return 1;   // d2h launch
      if (from == IN_GPU  && to == IN_SSD) return 1;   // d2s launch (same phase as d2h)
      if (from == IN_CPU  && to == IN_CPU) return 2;   // wait_d2h
      if (from == IN_SSD  && to == IN_SSD) return 2;   // wait_d2s (same phase as wait_d2h)
      if (from == IN_CPU  && to == IN_GPU) return 3;   // h2d launch
      if (from == IN_SSD  && to == IN_GPU) return 3;   // s2d launch (same phase as h2d)
      if (from == IN_GPU  && to == IN_GPU) return 4;   // wait_h2d / wait_s2d
      return 5;
    }
    bool operator<(const DataMovementHint& rhs) const {
      if (issued_time != rhs.issued_time) return issued_time < rhs.issued_time;
      return event_priority() < rhs.event_priority();
    }
    
    PageLocation from;
    PageLocation to;
    string human_readable_hint;
    int issued_time;
    Tensor* tensor;
};

} // namespace Simulator

#endif
