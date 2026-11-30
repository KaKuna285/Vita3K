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
#include <cstring>
#include <ctime>
#include <exception>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace renderer::vulkan::crash_diag {

enum CrumbFlags : uint32_t {
    CRUMB_MASKUPDATE = 1 << 0,
    CRUMB_INTERLOCK = 1 << 1,
    CRUMB_MASKED_FETCH = 1 << 2,
    CRUMB_ORDERED_FETCH = 1 << 3,
    CRUMB_FRAGMENT_DISABLED = 1 << 4,
    CRUMB_REWRITE = 1 << 5, // a mapped copy was rewritten with new data since the previous draw
    CRUMB_STALE = 1 << 6, // a mapped copy was stale since the previous draw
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
    // memory mapping check: the smallest distance between the end of a buffer the draw reads
    // and the end of its mapped block (negative = reads past the block, INT64_MIN = not mapped)
    int64_t headroom = INT64_MAX;
    uint32_t headroom_kind = 0;
    uint32_t headroom_addr = 0;
    uint32_t headroom_size = 0;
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
    EVENT_MAP = 5, // sceGxmMapMemory (extra = guest address)
    EVENT_UNMAP = 6, // sceGxmUnmapMemory (extra = guest address)
    EVENT_PAST_END = 7, // a draw reads past the end of its mapped block (extra = guest address)
    EVENT_UNMAPPED = 8, // a draw reads memory that is not mapped (extra = guest address)
    EVENT_REWRITE = 9, // mapped copy overwritten with different data while older frames may still read it (extra = guest address)
    EVENT_STALE = 10, // mapped copy differs from guest memory although it was not marked dirty (extra = guest address)
    EVENT_KIND_COUNT = 11,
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
inline std::atomic<uint64_t> event_totals[EVENT_KIND_COUNT]{};

inline void record_event(uint32_t kind, uint32_t extra = 0) {
    const uint64_t id = next_event.fetch_add(1, std::memory_order_relaxed);
    Event &e = events[id % EVENT_COUNT];
    e.after_draw = next_seq.load(std::memory_order_relaxed) - 1;
    e.kind = kind;
    e.extra = extra;
    e.seq = id;
    if (kind < EVENT_KIND_COUNT)
        event_totals[kind].fetch_add(1, std::memory_order_relaxed);
}

inline const char *event_name(uint32_t kind) {
    switch (kind) {
    case EVENT_TEX_REPLACE: return "texture replaced";
    case EVENT_STAGING_FULL_SUBMIT: return "staging full: mid-scene submit + wait";
    case EVENT_STAGING_GROW: return "staging buffer recreated bigger";
    case EVENT_STAGING_WAIT: return "waited for older staging buffer";
    case EVENT_MAP: return "memory mapped";
    case EVENT_UNMAP: return "memory unmapped";
    case EVENT_PAST_END: return "draw reads PAST THE END of its mapped block";
    case EVENT_UNMAPPED: return "draw reads UNMAPPED memory";
    case EVENT_REWRITE: return "mapped copy rewritten with new data (older frames in flight)";
    case EVENT_STALE: return "STALE mapped copy (guest memory changed without trap)";
    default: return "?";
    }
}

enum AccessKind : uint32_t {
    ACCESS_VERT_UNIFORM = 1,
    ACCESS_FRAG_UNIFORM = 2,
    ACCESS_VERTEX_STREAM = 3,
    ACCESS_INDEX = 4,
};

inline const char *access_name(uint32_t kind) {
    switch (kind) {
    case ACCESS_VERT_UNIFORM: return "vert uniform";
    case ACCESS_FRAG_UNIFORM: return "frag uniform";
    case ACCESS_VERTEX_STREAM: return "vertex stream";
    case ACCESS_INDEX: return "index";
    default: return "?";
    }
}

// everything below is only touched by the renderer thread
inline int64_t pending_headroom = INT64_MAX;
inline uint32_t pending_kind = 0;
inline uint32_t pending_addr = 0;
inline uint32_t pending_size = 0;
inline uint64_t current_frame = 0;
inline uint64_t problem_logs = 0;
inline uint32_t pending_flags = 0;
// guest address -> frame of the last copy into the mapped buffer
inline std::unordered_map<uint32_t, uint64_t> last_copy_frame;
// mapped blocks (guest address, size), kept to print them in the dump
inline std::vector<std::pair<uint32_t, uint32_t>> mapped_blocks;

inline void note_map(uint32_t addr, uint32_t size) {
    mapped_blocks.emplace_back(addr, size);
    record_event(EVENT_MAP, addr);
}

inline void note_unmap(uint32_t addr) {
    std::erase_if(mapped_blocks, [addr](const auto &block) { return block.first == addr; });
    last_copy_frame.clear();
    record_event(EVENT_UNMAP, addr);
}

// headroom = end of the mapped block - end of the access (INT64_MIN when not mapped)
inline void note_access(uint32_t kind, uint32_t addr, uint32_t size, int64_t headroom) {
    if (headroom < pending_headroom) {
        pending_headroom = headroom;
        pending_kind = kind;
        pending_addr = addr;
        pending_size = size;
    }
    if (headroom < 0) {
        record_event(headroom == INT64_MIN ? EVENT_UNMAPPED : EVENT_PAST_END, addr);
        if (problem_logs++ < 50) {
            if (headroom == INT64_MIN)
                LOG_ERROR("[crash_diag] draw {} reads unmapped memory: {} at 0x{:08X}, {} bytes", next_seq.load(), access_name(kind), addr, size);
            else
                LOG_ERROR("[crash_diag] draw {} reads {} bytes past its mapped block: {} at 0x{:08X}, {} bytes", next_seq.load(), -headroom, access_name(kind), addr, size);
        }
    }
}

// called right before Vita3K copies guest memory into the mapped buffer
inline void note_copy(uint32_t addr, uint32_t size, const void *mapped, const void *guest, bool expected_dirty) {
    if (!expected_dirty && size > 32 * 1024) {
        // big buffers are checked every draw: only compare the start and the end, where the
        // write protection does not cover the partial 4 KiB pages
        const auto *m = static_cast<const uint8_t *>(mapped);
        const auto *g = static_cast<const uint8_t *>(guest);
        constexpr uint32_t EDGE = 16 * 1024;
        if (std::memcmp(m, g, EDGE) == 0 && std::memcmp(m + size - EDGE, g + size - EDGE, EDGE) == 0)
            return;
    } else if (std::memcmp(mapped, guest, size) == 0) {
        return;
    }
    // these happen often, so they are only counted and flagged on the next draw
    if (!expected_dirty) {
        event_totals[EVENT_STALE].fetch_add(1, std::memory_order_relaxed);
        pending_flags |= CRUMB_STALE;
        return;
    }
    const auto it = last_copy_frame.find(addr);
    // up to 3 frames can still be executed by the GPU
    if (it != last_copy_frame.end() && it->second + 3 > current_frame) {
        event_totals[EVENT_REWRITE].fetch_add(1, std::memory_order_relaxed);
        pending_flags |= CRUMB_REWRITE;
    }
    last_copy_frame[addr] = current_frame;
}

// returns the sequence number of the crumb, also used as the checkpoint marker
inline uint64_t record(const Crumb &crumb) {
    const uint64_t seq = next_seq.fetch_add(1, std::memory_order_relaxed);
    Crumb &slot = crumbs[seq % CRUMB_COUNT];
    slot = crumb;
    slot.seq = seq;
    slot.headroom = pending_headroom;
    slot.headroom_kind = pending_kind;
    slot.headroom_addr = pending_addr;
    slot.headroom_size = pending_size;
    slot.flags |= pending_flags;
    pending_flags = 0;
    pending_headroom = INT64_MAX;
    pending_kind = 0;
    current_frame = crumb.frame;
    return seq;
}

// extra room after each mapped block (V3K_MAP_PAD in KiB, default 4 KiB like upstream)
inline uint32_t map_padding() {
    static const uint32_t pad = [] {
        uint32_t kib = 4;
        if (const char *env = std::getenv("V3K_MAP_PAD"))
            kib = std::max(4, std::atoi(env));
        LOG_WARN("[crash_diag] mapped blocks padded with {} KiB (V3K_MAP_PAD)", kib);
        return kib * 1024;
    }();
    return pad;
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
    char room[96] = "";
    if (c.headroom == INT64_MIN)
        std::snprintf(room, sizeof(room), " UNMAPPED(%s @%08X+%u)", access_name(c.headroom_kind), c.headroom_addr, c.headroom_size);
    else if (c.headroom != INT64_MAX)
        std::snprintf(room, sizeof(room), " room=%lld(%s @%08X+%u)", static_cast<long long>(c.headroom), access_name(c.headroom_kind), c.headroom_addr, c.headroom_size);
    char line[384];
    std::snprintf(line, sizeof(line), "  #%llu frame=%llu prim=%u idx=%u inst=%u color=0x%08X vert=%016llx frag=%016llx%s%s%s%s%s%s%s%s",
        static_cast<unsigned long long>(c.seq), static_cast<unsigned long long>(c.frame), c.primitive, c.index_count, c.instance_count,
        c.color_format, static_cast<unsigned long long>(c.vert_hash), static_cast<unsigned long long>(c.frag_hash),
        (c.flags & CRUMB_MASKUPDATE) ? " maskupdate" : "",
        (c.flags & CRUMB_INTERLOCK) ? " interlock" : "",
        (c.flags & CRUMB_MASKED_FETCH) ? " masked_fetch" : "",
        (c.flags & CRUMB_ORDERED_FETCH) ? " ordered_fetch" : "",
        (c.flags & CRUMB_FRAGMENT_DISABLED) ? " frag_disabled" : "",
        (c.flags & CRUMB_REWRITE) ? " REWRITE" : "",
        (c.flags & CRUMB_STALE) ? " STALE" : "", room);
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
        std::snprintf(line, sizeof(line), "memory mapping events in total: map=%llu unmap=%llu past_end=%llu unmapped=%llu rewrite=%llu stale=%llu",
            static_cast<unsigned long long>(event_totals[EVENT_MAP].load()), static_cast<unsigned long long>(event_totals[EVENT_UNMAP].load()),
            static_cast<unsigned long long>(event_totals[EVENT_PAST_END].load()), static_cast<unsigned long long>(event_totals[EVENT_UNMAPPED].load()),
            static_cast<unsigned long long>(event_totals[EVENT_REWRITE].load()), static_cast<unsigned long long>(event_totals[EVENT_STALE].load()));
        out(line);
        out("mapped blocks (guest address, size):");
        for (const auto &[addr, size] : mapped_blocks) {
            std::snprintf(line, sizeof(line), "  0x%08X - 0x%08X (%u bytes)", addr, addr + size, size);
            out(line);
        }
        const uint64_t last_event = next_event.load() - 1;
        const uint64_t window_start = (gpu_lowest > 2000) ? gpu_lowest - 2000 : 0;
        out("events from 2000 draws before the GPU position until the crash (after_draw = last draw recorded before it):");
        const uint64_t first_event = (last_event > EVENT_COUNT) ? last_event - EVENT_COUNT + 1 : 1;
        for (uint64_t id = first_event; id <= last_event; id++) {
            const Event &e = events[id % EVENT_COUNT];
            if (e.seq != id || e.after_draw < window_start)
                continue;
            std::snprintf(line, sizeof(line), "  after draw #%llu: %s (0x%X)%s", static_cast<unsigned long long>(e.after_draw), event_name(e.kind), e.extra,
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
