// Standalone C++ port of vllm_ascend.eplb.realtime_eplb.solve_realtime_placement
// (current Python naive planner: R=1, local-row decompose).
//
//   g++ -O2 -std=c++17 -o /tmp/solve_bench solve_realtime_placement_bench.cpp
//   /tmp/solve_bench

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace rt_eplb_cpp {

constexpr int kMaxRanks = 64;
constexpr int kMaxExperts = 896;
// R=1: one replica *slot* per rank, but one expert can land on many ranks.
constexpr int kMaxInst = kMaxRanks;

struct Transfer {
    int expert;
    int source;
    int target;
    int64_t quota;
};

struct Placement {
    std::vector<Transfer> transfers;
    std::vector<int> physical_ids[kMaxExperts];
    std::vector<int64_t> quotas[kMaxExperts];
    std::vector<int64_t> local_alloc[kMaxExperts];
    int64_t rank_loads_before[kMaxRanks]{};
    int64_t rank_loads_after[kMaxRanks]{};
    int threshold = 0;
    int num_ranks = 0;
    int num_experts = 0;
};

bool try_threshold(const int64_t* global_loads,
                   int num_ranks,
                   int masters_per_rank,
                   int threshold,
                   int min_tokens,
                   std::vector<Transfer>* out) {
    const int num_experts = num_ranks * masters_per_rank;
    int64_t rank_loads[kMaxRanks];
    int64_t excess[kMaxRanks];
    int64_t slack[kMaxRanks];
    bool slot_used[kMaxRanks]{};
    int64_t exported[kMaxExperts]{};
    for (int r = 0; r < num_ranks; ++r) {
        int64_t sum = 0;
        const int first = r * masters_per_rank;
        for (int m = 0; m < masters_per_rank; ++m) {
            sum += global_loads[first + m];
        }
        rank_loads[r] = sum;
        excess[r] = std::max<int64_t>(sum - threshold, 0);
        slack[r] = std::max<int64_t>(threshold - sum, 0);
    }

    int source_order[kMaxRanks];
    std::iota(source_order, source_order + num_ranks, 0);
    std::sort(source_order, source_order + num_ranks, [&](int a, int b) {
        if (excess[a] != excess[b]) {
            return excess[a] > excess[b];
        }
        return a < b;
    });

    out->clear();
    for (int si = 0; si < num_ranks; ++si) {
        const int source = source_order[si];
        if (excess[source] <= 0) {
            continue;
        }
        int expert_order[kMaxRanks];
        const int first = source * masters_per_rank;
        for (int m = 0; m < masters_per_rank; ++m) {
            expert_order[m] = first + m;
        }
        std::sort(expert_order, expert_order + masters_per_rank, [&](int a, int b) {
            if (global_loads[a] != global_loads[b]) {
                return global_loads[a] > global_loads[b];
            }
            return a < b;
        });

        for (int ei = 0; ei < masters_per_rank; ++ei) {
            const int expert = expert_order[ei];
            while (excess[source] > 0) {
                const int64_t available = global_loads[expert] - exported[expert] - 1;
                if (available < min_tokens) {
                    break;
                }
                int target = -1;
                int64_t best_slack = -1;
                for (int r = 0; r < num_ranks; ++r) {
                    if (r == source || slot_used[r] || slack[r] < min_tokens) {
                        continue;
                    }
                    if (slack[r] > best_slack) {
                        best_slack = slack[r];
                        target = r;
                    }
                }
                if (target < 0) {
                    break;
                }
                const int64_t quota = std::min(
                    available,
                    std::min(slack[target], std::max(excess[source], static_cast<int64_t>(min_tokens))));
                if (quota < min_tokens) {
                    break;
                }
                out->push_back({expert, source, target, quota});
                slot_used[target] = true;
                exported[expert] += quota;
                const int64_t source_excess = excess[source];
                excess[source] = std::max<int64_t>(source_excess - quota, 0);
                if (quota > source_excess) {
                    slack[source] += quota - source_excess;
                }
                slack[target] -= quota;
            }
            if (excess[source] <= 0) {
                break;
            }
        }
        if (excess[source] > 0) {
            return false;
        }
    }
    (void)num_experts;
    return true;
}

void decompose_local(const int64_t* loads_per_rank,
                     int num_ranks,
                     int num_experts,
                     int source_rank,
                     int physical_per_rank,
                     Placement* p) {
    for (int expert = 0; expert < num_experts; ++expert) {
        const auto& inst_quotas = p->quotas[expert];
        const auto& pids = p->physical_ids[expert];
        const int count = static_cast<int>(inst_quotas.size());
        if (count > kMaxInst) {
            throw std::runtime_error("instance count exceeds kMaxInst");
        }
        int64_t host_remaining[kMaxRanks];
        for (int r = 0; r < num_ranks; ++r) {
            host_remaining[r] = loads_per_rank[r * num_experts + expert];
        }
        int hosts[kMaxInst]{};
        int64_t remote_cap[kMaxInst]{};
        int64_t my_alloc[kMaxInst]{};
        const int64_t my_load = host_remaining[source_rank];
        int64_t rem_my = my_load;

        for (int j = 0; j < count; ++j) {
            hosts[j] = pids[j] / physical_per_rank;
            const int64_t quota = inst_quotas[j];
            const int64_t local_fill = std::min(host_remaining[hosts[j]], quota);
            host_remaining[hosts[j]] -= local_fill;
            remote_cap[j] = quota - local_fill;
            if (hosts[j] == source_rank) {
                my_alloc[j] += local_fill;
                rem_my -= local_fill;
            }
        }
        rem_my = std::max<int64_t>(rem_my, 0);

        int64_t total_remote = 0;
        for (int j = 0; j < count; ++j) {
            total_remote += remote_cap[j];
        }
        if (rem_my > 0 && total_remote > 0) {
            int64_t assigned = 0;
            int64_t remainders[kMaxInst];
            for (int j = 0; j < count; ++j) {
                remainders[j] = -1;
            }
            for (int j = 0; j < count; ++j) {
                if (hosts[j] == source_rank || remote_cap[j] <= 0) {
                    continue;
                }
                const int64_t scaled = rem_my * remote_cap[j];
                const int64_t share = scaled / total_remote;
                my_alloc[j] += share;
                remainders[j] = scaled % total_remote;
                assigned += share;
            }
            int64_t leftover = rem_my - assigned;
            while (leftover > 0) {
                int best = -1;
                for (int j = 0; j < count; ++j) {
                    if (hosts[j] == source_rank || remainders[j] < 0) {
                        continue;
                    }
                    if (best < 0 || remainders[j] > remainders[best] ||
                        (remainders[j] == remainders[best] &&
                         (hosts[j] < hosts[best] || (hosts[j] == hosts[best] && j < best)))) {
                        best = j;
                    }
                }
                if (best < 0) {
                    break;
                }
                my_alloc[best] += 1;
                remainders[best] = -1;
                leftover -= 1;
            }
        }
        int64_t sum = 0;
        p->local_alloc[expert].assign(my_alloc, my_alloc + count);
        for (int j = 0; j < count; ++j) {
            sum += my_alloc[j];
        }
        if (sum != my_load) {
            char buf[128];
            std::snprintf(buf, sizeof(buf),
                          "local quota split mismatch expert=%d alloc=%lld load=%lld",
                          expert,
                          static_cast<long long>(sum),
                          static_cast<long long>(my_load));
            throw std::runtime_error(buf);
        }
    }
}

Placement solve(const int64_t* loads_per_rank,
                int num_ranks,
                int num_experts,
                int source_rank,
                float balance_threshold,
                int min_tokens) {
    if (num_experts % num_ranks != 0) {
        throw std::runtime_error("experts not divisible by ranks");
    }
    const int masters = num_experts / num_ranks;
    const int physical_per_rank = masters + 1;

    int64_t global_loads[kMaxExperts]{};
    for (int e = 0; e < num_experts; ++e) {
        int64_t sum = 0;
        for (int r = 0; r < num_ranks; ++r) {
            sum += loads_per_rank[r * num_experts + e];
        }
        global_loads[e] = sum;
    }

    Placement p;
    p.num_ranks = num_ranks;
    p.num_experts = num_experts;
    int64_t total = 0;
    int64_t max_load = 0;
    for (int r = 0; r < num_ranks; ++r) {
        int64_t sum = 0;
        for (int m = 0; m < masters; ++m) {
            sum += global_loads[r * masters + m];
        }
        p.rank_loads_before[r] = sum;
        total += sum;
        max_load = std::max(max_load, sum);
    }

    const int lower = static_cast<int>(
        std::ceil(static_cast<double>(total) / num_ranks * std::max(balance_threshold, 1.0f)));
    const int upper = static_cast<int>(std::max(max_load, static_cast<int64_t>(lower)));
    int best_threshold = upper;
    std::vector<Transfer> best;
    int lo = lower;
    int hi = upper;
    std::vector<Transfer> probe_xfers;
    probe_xfers.reserve(num_ranks);
    while (lo <= hi) {
        const int probe = (lo + hi) / 2;
        if (try_threshold(global_loads, num_ranks, masters, probe, min_tokens, &probe_xfers)) {
            best_threshold = probe;
            best = probe_xfers;
            hi = probe - 1;
        } else {
            lo = probe + 1;
        }
    }
    p.threshold = best_threshold;
    p.transfers = std::move(best);

    for (int e = 0; e < num_experts; ++e) {
        p.physical_ids[e] = {(e / masters) * physical_per_rank + (e % masters)};
        p.quotas[e] = {global_loads[e]};
    }
    for (const auto& t : p.transfers) {
        p.physical_ids[t.expert].push_back(t.target * physical_per_rank + masters);
        p.quotas[t.expert][0] -= t.quota;
        p.quotas[t.expert].push_back(t.quota);
    }

    decompose_local(loads_per_rank, num_ranks, num_experts, source_rank, physical_per_rank, &p);

    for (int e = 0; e < num_experts; ++e) {
        for (size_t i = 0; i < p.quotas[e].size(); ++i) {
            p.rank_loads_after[p.physical_ids[e][i] / physical_per_rank] += p.quotas[e][i];
        }
    }
    return p;
}

double imb(const int64_t* loads, int n) {
    int64_t mx = 0;
    int64_t sum = 0;
    for (int i = 0; i < n; ++i) {
        mx = std::max(mx, loads[i]);
        sum += loads[i];
    }
    const double mean = std::max(static_cast<double>(sum) / n, 1.0);
    return static_cast<double>(mx) / mean;
}

void fill_rand(int64_t* loads, int ranks, int experts, uint32_t seed) {
    uint32_t s = seed;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return s;
    };
    for (int i = 0; i < ranks * experts; ++i) {
        loads[i] = static_cast<int64_t>(rnd() % 40);
    }
    for (int e = 0; e < 4; ++e) {
        loads[0 * experts + e] += 400;
    }
    for (int e = 0; e < 3; ++e) {
        loads[3 * experts + e] += 300;
    }
}

void check_ut_8x32() {
    constexpr int R = 8;
    constexpr int E = 32;
    int64_t loads[R * E];
    for (int i = 0; i < R * E; ++i) {
        loads[i] = 20;
    }
    for (int e = 0; e < 4; ++e) {
        loads[e] = 400;
    }
    const auto p = solve(loads, R, E, 0, 1.1f, 8);
    const double before = imb(p.rank_loads_before, R);
    const double after = imb(p.rank_loads_after, R);
    if (before <= 1.5 || after >= before || after > 1.15) {
        std::fprintf(stderr, "FAIL 8x32 imb %.4f -> %.4f\n", before, after);
        std::exit(1);
    }
    for (int e = 0; e < E; ++e) {
        int64_t s = 0;
        for (auto v : p.local_alloc[e]) {
            s += v;
        }
        if (s != loads[e]) {
            std::fprintf(stderr, "FAIL local alloc expert %d\n", e);
            std::exit(1);
        }
    }
    std::printf("UT 8x32 PASS  imb %.4f -> %.4f  replicas=%zu  threshold=%d\n",
                before,
                after,
                p.transfers.size(),
                p.threshold);
}

double bench_ms(const int64_t* loads, int ranks, int experts, int source, int rounds) {
    solve(loads, ranks, experts, source, 1.1f, 1024);
    double best = 1e9;
    double sum = 0;
    for (int i = 0; i < rounds; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        auto p = solve(loads, ranks, experts, source, 1.1f, 1024);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best = std::min(best, ms);
        sum += ms;
        if (i == rounds - 1) {
            std::printf("  last: replicas=%zu imb %.4f -> %.4f threshold=%d  %.3f ms\n",
                        p.transfers.size(),
                        imb(p.rank_loads_before, ranks),
                        imb(p.rank_loads_after, ranks),
                        p.threshold,
                        ms);
        }
    }
    std::printf("  min=%.3f ms  mean=%.3f ms  (%d runs)\n", best, sum / rounds, rounds);
    return best;
}

}  // namespace rt_eplb_cpp

extern "C" int solve_realtime_placement_c(
    const int64_t* loads_per_rank,
    int num_ranks,
    int num_experts,
    int source_rank,
    float balance_threshold,
    int min_tokens,
    int* n_transfers,
    int* xfer_expert,
    int* xfer_src,
    int* xfer_tgt,
    int64_t* xfer_quota,
    int* n_inst,
    int* physical_ids,
    int64_t* quotas,
    int64_t* local_alloc,
    int64_t* rank_before,
    int64_t* rank_after,
    int* threshold) {
    try {
        const auto p = rt_eplb_cpp::solve(
            loads_per_rank,
            num_ranks,
            num_experts,
            source_rank,
            balance_threshold,
            min_tokens);
        if (static_cast<int>(p.transfers.size()) > rt_eplb_cpp::kMaxRanks) {
            return -2;
        }
        *n_transfers = static_cast<int>(p.transfers.size());
        for (int i = 0; i < *n_transfers; ++i) {
            xfer_expert[i] = p.transfers[i].expert;
            xfer_src[i] = p.transfers[i].source;
            xfer_tgt[i] = p.transfers[i].target;
            xfer_quota[i] = p.transfers[i].quota;
        }
        int cursor = 0;
        for (int e = 0; e < num_experts; ++e) {
            const int count = static_cast<int>(p.physical_ids[e].size());
            n_inst[e] = count;
            for (int j = 0; j < count; ++j) {
                physical_ids[cursor] = p.physical_ids[e][j];
                quotas[cursor] = p.quotas[e][j];
                local_alloc[cursor] = p.local_alloc[e][j];
                ++cursor;
            }
        }
        for (int r = 0; r < num_ranks; ++r) {
            rank_before[r] = p.rank_loads_before[r];
            rank_after[r] = p.rank_loads_after[r];
        }
        *threshold = p.threshold;
        return 0;
    } catch (...) {
        return -1;
    }
}

#ifndef RT_EPLB_SOLVE_NO_MAIN
int main() {
    rt_eplb_cpp::check_ut_8x32();

    int64_t loads[rt_eplb_cpp::kMaxRanks * rt_eplb_cpp::kMaxExperts];
    rt_eplb_cpp::fill_rand(loads, 64, 896, 0);
    std::printf("\n64x896 rand (same skew as Python bench)\n");
    rt_eplb_cpp::bench_ms(loads, 64, 896, 0, 20);

    int64_t hot[rt_eplb_cpp::kMaxRanks * rt_eplb_cpp::kMaxExperts];
    for (int i = 0; i < 64 * 896; ++i) {
        hot[i] = 20;
    }
    for (int e = 0; e < 8; ++e) {
        hot[e] = 400;
    }
    for (int e = 0; e < 6; ++e) {
        hot[5 * 896 + e] = 350;
    }
    std::printf("\n64x896 hotter\n");
    rt_eplb_cpp::bench_ms(hot, 64, 896, 7, 20);
    return 0;
}
#endif
