#pragma once

#include <cstdint>

// Passive diagnostics only: BOOT_TS is generated in the kernel SOF handling
// path, not an independent sensor timestamp. These thresholds never reject a
// frame or change camera/model validity.
class CameraEventTiming {
public:
  struct Sample {
    uint64_t sof_delta_ns;
    uint64_t event_age_ns;
    uint64_t suppressed;
    bool report;
  };

  Sample observe(uint64_t sof, uint64_t received) {
    const uint64_t delta = last_sof && sof > last_sof ? sof - last_sof : 0;
    const uint64_t age = received > sof ? received - sof : 0;
    last_sof = sof;

    // At 20 Hz, 75 ms catches a long SOF interval or delayed event handling.
    const bool anomalous = delta > 75000000ULL || age > 75000000ULL;
    const bool report = anomalous && (!last_report || received - last_report >= 1000000000ULL);
    Sample sample{delta, age, suppressed, report};
    if (report) {
      last_report = received;
      suppressed = 0;
    } else if (anomalous) {
      ++suppressed;
    }
    return sample;
  }

private:
  uint64_t last_sof = 0;
  uint64_t last_report = 0;
  uint64_t suppressed = 0;
};

// Separate from the 75 ms diagnostic threshold. The original IFE + BPS
// wait budgets are 100 + 50 ms. Never forward a stale backlog after a stall.
inline bool road_frame_current(uint64_t sof, uint64_t now) {
  return sof != 0 && now >= sof && now - sof < 150000000ULL;
}

// Unlike a SOF delta, this also sees a complete absence of events. The owner
// polls this even when the only active camera is on a different stream.
struct RoadProgress {
  uint64_t dequeued = 0, submitted = 0, delivered = 0, last_report = 0;

  bool stalled(uint64_t now) {
    if (!delivered) delivered = now;  // startup grace
    if (now < delivered || now - delivered < 200000000ULL) return false;
    if (last_report && now - last_report < 1000000000ULL) return false;
    last_report = now;
    return true;
  }
};
