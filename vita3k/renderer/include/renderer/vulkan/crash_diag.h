// DEBUG BUILD ONLY: records the last Vulkan draws and dumps them to the log when the
// emulator terminates (for example on vk::DeviceLostError). Not meant for upstream.

#pragma once

#include <util/hash.h>
#include <util/log.h>

#include <vkutil/vkutil.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <string>
#include <thread>

namespace renderer::vulkan::crash_diag {

enum CrumbFlags : uint32_t {
    CRUMB_MASKUPDATE = 1 << 0,
    CRUMB_INTERLOCK = 1 << 1,
    CRUMB_MASKED_FETCH = 1 << 2,
    CRUMB_ORDERED_FETCH = 1 << 3,
    CRUMB_FRAGMENT_DISABLED = 1 << 4,
};

struct Crumb {
    uint64_t seq = 0;
    uint64_t frame = 0;
    uint64_t vert_hash = 0;
    uint64_t frag_hash = 0;
    uint32_t color_format = 0;
    uint32_t primitive = 0;
    uint32_t index_count = 0;
    uint32_t instance_count = 0;
    uint32_t flags = 0;
};

constexpr size_t CRUMB_COUNT = 16384;
constexpr size_t CRUMB_DUMP_COUNT = 48;

inline std::array<Crumb, CRUMB_COUNT> crumbs{};
inline std::atomic<uint64_t> next_seq{ 1 };
inline vk::Queue checkpoint_queue{};
inline bool use_checkpoints = false;
inline std::terminate_handler previous_terminate = nullptr;

inline uint64_t short_hash(const Sha256Hash &hash) {
    uint64_t result = 0;
    for (int i = 0; i < 8; i++)
        result = (result << 8) | hash[i];
    return result;
}

// texture cache events, stamped with the sequence number of the last recorded draw
enum EventKind : uint32_t {
    EVENT_TEX_REPLACE = 1, // a cached texture slot gets a new image
    EVENT_STAGING_FULL_SUBMIT = 2, // all staging buffers used by the scene: prerender submitted and waited mid-scene
    EVENT_STAGING_GROW = 3, // a staging buffer was destroyed and recreated bigger
    EVENT_STAGING_WAIT = 4, // waited for a staging buffer of an older scene
};

struct Event {
    uint64_t seq = 0;
    uint64_t after_draw = 0;
    uint32_t kind = 0;
    uint32_t extra = 0;
};

constexpr size_t EVENT_COUNT = 4096;
inline std::array<Event, EVENT_COUNT> events{};
inline std::atomic<uint64_t> next_event{ 1 };
inline std::atomic<uint64_t> event_totals[5]{};

inline void record_event(uint32_t kind, uint32_t extra = 0) {
    const uint64_t id = next_event.fetch_add(1, std::memory_order_relaxed);
    Event &e = events[id % EVENT_COUNT];
    e.after_draw = next_seq.load(std::memory_order_relaxed) - 1;
    e.kind = kind;
    e.extra = extra;
    e.seq = id;
    if (kind < 5)
        event_totals[kind].fetch_add(1, std::memory_order_relaxed);
}

inline const char *event_name(uint32_t kind) {
    switch (kind) {
    case EVENT_TEX_REPLACE: return "texture replaced";
    case EVENT_STAGING_FULL_SUBMIT: return "staging full: mid-scene submit + wait";
    case EVENT_STAGING_GROW: return "staging buffer recreated bigger";
    case EVENT_STAGING_WAIT: return "waited for older staging buffer";
    default: return "?";
    }
}

// returns the sequence number of the crumb, also used as the checkpoint marker
inline uint64_t record(const Crumb &crumb) {
    const uint64_t seq = next_seq.fetch_add(1, std::memory_order_relaxed);
    Crumb &slot = crumbs[seq % CRUMB_COUNT];
    slot = crumb;
    slot.seq = seq;
    return seq;
}

// The normal log is asynchronous and drops repeated lines, so on a crash the dump is written
// directly to stderr and to ~/vita3k-crash-diag.txt, and flushed right away
inline std::FILE *dump_file = nullptr;

inline void out(const char *line) {
    std::fprintf(stderr, "[crash_diag] %s\n", line);
    std::fflush(stderr);
    if (dump_file) {
        std::fprintf(dump_file, "%s\n", line);
        std::fflush(dump_file);
    }
}

inline void out_crumb(const Crumb &c) {
    char line[256];
    std::snprintf(line, sizeof(line), "  #%llu frame=%llu prim=%u idx=%u inst=%u color=0x%08X vert=%016llx frag=%016llx%s%s%s%s%s",
        static_cast<unsigned long long>(c.seq), static_cast<unsigned long long>(c.frame), c.primitive, c.index_count, c.instance_count,
        c.color_format, static_cast<unsigned long long>(c.vert_hash), static_cast<unsigned long long>(c.frag_hash),
        (c.flags & CRUMB_MASKUPDATE) ? " maskupdate" : "",
        (c.flags & CRUMB_INTERLOCK) ? " interlock" : "",
        (c.flags & CRUMB_MASKED_FETCH) ? " masked_fetch" : "",
        (c.flags & CRUMB_ORDERED_FETCH) ? " ordered_fetch" : "",
        (c.flags & CRUMB_FRAGMENT_DISABLED) ? " frag_disabled" : "");
    out(line);
}

inline uint64_t gpu_lowest = 0;
inline uint64_t gpu_highest = 0;

inline void dump() {
    if (const char *home = std::getenv("HOME")) {
        const std::string path = std::string(home) + "/vita3k-crash-diag.txt";
        dump_file = std::fopen(path.c_str(), "a");
    }

    char line[256];
    const std::time_t now = std::time(nullptr);
    std::strftime(line, sizeof(line), "==== crash at %Y-%m-%d %H:%M:%S ====", std::localtime(&now));
    out(line);

    const uint64_t last = next_seq.load() - 1;
    std::snprintf(line, sizeof(line), "last %zu Vulkan draws recorded on the CPU side (newest last):", CRUMB_DUMP_COUNT);
    out(line);
    const uint64_t first = (last > CRUMB_DUMP_COUNT) ? last - CRUMB_DUMP_COUNT + 1 : 1;
    for (uint64_t seq = first; seq <= last; seq++) {
        const Crumb &c = crumbs[seq % CRUMB_COUNT];
        if (c.seq == seq)
            out_crumb(c);
    }

    if (!use_checkpoints) {
        out("VK_NV_device_diagnostic_checkpoints not available, no GPU-side position");
    } else {
        try {
            const auto checkpoints = checkpoint_queue.getCheckpointDataNV();
            std::snprintf(line, sizeof(line), "GPU checkpoints (%zu): the draw the GPU was working on when it failed", checkpoints.size());
            out(line);
            uint64_t lowest = UINT64_MAX, highest = 0;
            for (const auto &cp : checkpoints) {
                const uint64_t seq = reinterpret_cast<uint64_t>(cp.pCheckpointMarker);
                std::snprintf(line, sizeof(line), "  stage=%s marker=#%llu", vk::to_string(cp.stage).c_str(), static_cast<unsigned long long>(seq));
                out(line);
                lowest = std::min(lowest, seq);
                highest = std::max(highest, seq);
            }
            if (!checkpoints.empty()) {
                gpu_lowest = lowest;
                gpu_highest = highest;
            }
            if (!checkpoints.empty()) {
                // the failing draw is between the last one the GPU finished and the last one it started
                constexpr uint64_t MAX_WINDOW = 400;
                const uint64_t from = (lowest > 2) ? lowest - 2 : 1;
                const uint64_t to = std::min(highest + 2, from + MAX_WINDOW);
                std::snprintf(line, sizeof(line), "draws #%llu to #%llu (around the GPU position, %llu draws behind the CPU):",
                    static_cast<unsigned long long>(from), static_cast<unsigned long long>(to), static_cast<unsigned long long>(last - highest));
                out(line);
                for (uint64_t seq = from; seq <= to; seq++) {
                    const Crumb &c = crumbs[seq % CRUMB_COUNT];
                    if (c.seq == seq)
                        out_crumb(c);
                }
            }
        } catch (const std::exception &e) {
            std::snprintf(line, sizeof(line), "could not read GPU checkpoints: %s", e.what());
            out(line);
        }
    }

    {
        std::snprintf(line, sizeof(line), "texture cache events in total: replaced=%llu full_submit=%llu staging_grow=%llu staging_wait=%llu",
            static_cast<unsigned long long>(event_totals[EVENT_TEX_REPLACE].load()), static_cast<unsigned long long>(event_totals[EVENT_STAGING_FULL_SUBMIT].load()),
            static_cast<unsigned long long>(event_totals[EVENT_STAGING_GROW].load()), static_cast<unsigned long long>(event_totals[EVENT_STAGING_WAIT].load()));
        out(line);
        const uint64_t last_event = next_event.load() - 1;
        const uint64_t window_start = (gpu_lowest > 2000) ? gpu_lowest - 2000 : 0;
        out("texture cache events from 2000 draws before the GPU position until the crash (after_draw = last draw recorded before it):");
        const uint64_t first_event = (last_event > EVENT_COUNT) ? last_event - EVENT_COUNT + 1 : 1;
        for (uint64_t id = first_event; id <= last_event; id++) {
            const Event &e = events[id % EVENT_COUNT];
            if (e.seq != id || e.after_draw < window_start)
                continue;
            std::snprintf(line, sizeof(line), "  after draw #%llu: %s (%u)%s", static_cast<unsigned long long>(e.after_draw), event_name(e.kind), e.extra,
                (gpu_lowest && e.after_draw >= gpu_lowest && e.after_draw <= gpu_highest) ? "  <-- inside the GPU window" : "");
            out(line);
        }
    }

    if (dump_file) {
        std::fclose(dump_file);
        dump_file = nullptr;
    }
}

inline std::atomic<bool> dumped{ false };
inline std::atomic<bool> handler_installed{ false };
inline std::atomic<bool> dump_done{ false };

inline void terminate_handler() {
    // only once, even if several threads terminate
    if (!dumped.exchange(true)) {
        try {
            dump();
        } catch (...) {
        }
        dump_done = true;
    } else {
        // another thread is writing the dump, give it time to finish before aborting
        for (int i = 0; i < 500 && !dump_done; i++)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (previous_terminate)
        previous_terminate();
    std::abort();
}

inline void install(vk::Queue queue, bool checkpoints) {
    checkpoint_queue = queue;
    use_checkpoints = checkpoints;
    // the renderer is created again for every game, but the handler must only be chained once
    if (!handler_installed.exchange(true))
        previous_terminate = std::set_terminate(terminate_handler);
    LOG_INFO("[crash_diag] enabled, GPU checkpoints: {}", checkpoints ? "yes" : "no");
}

} // namespace renderer::vulkan::crash_diag
