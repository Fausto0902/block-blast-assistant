#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

static constexpr uint64_t COL_0_MASK = 0x0101010101010101ULL;
static constexpr uint64_t COL_7_MASK = 0x8080808080808080ULL;
static constexpr uint64_t NOT_COL_7 = ~COL_7_MASK;
static constexpr uint64_t NOT_COL_67 = ~(COL_7_MASK | (COL_7_MASK >> 1));
static constexpr uint64_t LEFT_4_COLS = 0x0F0F0F0F0F0F0F0FULL;
static constexpr uint64_t ROW_0_MASK = 0x00000000000000FFULL;
static constexpr uint64_t ROW_7_MASK = 0xFF00000000000000ULL;

static constexpr uint64_t ROW_MASKS[8] = {
    0xFFULL << 0,  0xFFULL << 8,  0xFFULL << 16, 0xFFULL << 24,
    0xFFULL << 32, 0xFFULL << 40, 0xFFULL << 48, 0xFFULL << 56
};

static constexpr uint64_t COL_MASKS[8] = {
    COL_0_MASK << 0, COL_0_MASK << 1, COL_0_MASK << 2, COL_0_MASK << 3,
    COL_0_MASK << 4, COL_0_MASK << 5, COL_0_MASK << 6, COL_0_MASK << 7
};

struct ProbePiece {
    uint64_t mask;
    int rows;
    int cols;
    float weight;
};

static constexpr ProbePiece PROBE_CATALOG[19] = {
    {0x0000000000000001ULL, 1, 1, 0.6f},
    {0x0000000000000003ULL, 1, 2, 1.0f},
    {0x0000000000000101ULL, 2, 1, 1.0f},
    {0x0000000000000007ULL, 1, 3, 1.2f},
    {0x0000000000010101ULL, 3, 1, 1.2f},
    {0x000000000000000FULL, 1, 4, 1.1f},
    {0x0000000001010101ULL, 4, 1, 1.1f},
    {0x000000000000001FULL, 1, 5, 1.3f},
    {0x0000000101010101ULL, 5, 1, 1.3f},
    {0x0000000000000303ULL, 2, 2, 1.3f},
    {0x0000000000000707ULL, 2, 3, 1.4f},
    {0x0000000000030303ULL, 3, 2, 1.4f},
    {0x0000000000070707ULL, 3, 3, 1.6f},
    {0x0000000000070101ULL, 3, 3, 1.2f},
    {0x0000000000070404ULL, 3, 3, 1.2f},
    {0x0000000000010107ULL, 3, 3, 1.2f},
    {0x0000000000040407ULL, 3, 3, 1.2f},
    {0x0000000000000702ULL, 2, 3, 1.0f},
    {0x0000000000000603ULL, 2, 3, 1.0f}
};

static inline int popcnt64(uint64_t x) {
    return __builtin_popcountll(x);
}

static inline uint64_t apply_move(uint64_t board, uint64_t p_mask, int& lines_out) {
    uint64_t nb = board | p_mask;
    uint64_t clear = 0;
    int lines = 0;
    for (int r = 0; r < 8; ++r) {
        if ((nb & ROW_MASKS[r]) == ROW_MASKS[r]) { clear |= ROW_MASKS[r]; ++lines; }
    }
    for (int c = 0; c < 8; ++c) {
        if ((nb & COL_MASKS[c]) == COL_MASKS[c]) { clear |= COL_MASKS[c]; ++lines; }
    }
    if (clear) nb &= ~clear;
    lines_out = lines;
    return nb;
}

static inline int single_move_points(int lines) {
    return (lines <= 0) ? 0 : (100 * lines * (lines + 1)) / 2;
}

static inline void order_and_holes(uint64_t board, int& holes, int& trans, int& order_pct) {
    uint64_t empty = ~board;
    uint64_t left_blk = (board << 1) | COL_0_MASK;
    uint64_t right_blk = (board >> 1) | COL_7_MASK;
    uint64_t up_blk = (board << 8) | ROW_0_MASK;
    uint64_t down_blk = (board >> 8) | ROW_7_MASK;

    uint64_t h4 = empty & left_blk & right_blk & up_blk & down_blk;
    uint64_t ul = up_blk & left_blk;
    uint64_t dr = down_blk & right_blk;
    uint64_t h34 = empty & ((ul & (right_blk | down_blk)) | (dr & (up_blk | left_blk)));
    uint64_t h3 = h34 & ~h4;

    holes = popcnt64(h4) * 3 + popcnt64(h3);
    int h_trans = popcnt64((board ^ (board >> 1)) & NOT_COL_7);
    int v_trans = popcnt64(board ^ (board >> 8));
    trans = h_trans + v_trans;

    int h_adj = popcnt64(board & ((board >> 1) & NOT_COL_7));
    int v_adj = popcnt64(board & (board >> 8));
    int order_raw = (h_adj + v_adj) * 8 - holes * 22 - trans * 3;
    order_pct = std::max(0, std::min(100, 50 + order_raw / 3));
}
static inline float expectimax_next_round(uint64_t board, int t_idx, int& ready_pct_out) {
    int occ = popcnt64(board);
    uint64_t e = ~board;

    uint64_t h2 = e & ((e >> 1) & NOT_COL_7);
    uint64_t h3 = h2 & ((e >> 2) & NOT_COL_67);
    uint64_t h4 = h2 & ((h2 >> 2) & NOT_COL_67);
    int fit_1x5 = popcnt64(h4 & ((e >> 4) & LEFT_4_COLS));

    uint64_t v2 = e & (e >> 8);
    uint64_t v4 = v2 & (v2 >> 16);
    int fit_5x1 = popcnt64(v4 & (e >> 32));
    int fit_3x3 = popcnt64(h3 & (h3 >> 8) & (h3 >> 16));

    float total_w = 0.0f, fit_w = 0.0f, clear_w = 0.0f;
    for (int i = 0; i < 19; ++i) {
        const auto& pp = PROBE_CATALOG[i];
        total_w += pp.weight;
        bool can_fit = false, can_clear = false;
        for (int r = 0; r <= 8 - pp.rows; ++r) {
            for (int c = 0; c <= 8 - pp.cols; ++c) {
                uint64_t m = pp.mask << (r * 8 + c);
                if ((board & m) == 0) {
                    can_fit = true;
                    uint64_t nb = board | m;
                    for (int rr = 0; rr < pp.rows; ++rr) {
                        if ((nb & ROW_MASKS[r + rr]) == ROW_MASKS[r + rr]) { can_clear = true; break; }
                    }
                    if (!can_clear) {
                        for (int cc = 0; cc < pp.cols; ++cc) {
                            if ((nb & COL_MASKS[c + cc]) == COL_MASKS[c + cc]) { can_clear = true; break; }
                        }
                    }
                    if (can_clear) break;
                }
            }
            if (can_clear) break;
        }
        if (can_fit) fit_w += pp.weight;
        if (can_clear) clear_w += pp.weight;
    }

    float survival_ratio = fit_w / total_w;
    float combo_ratio = clear_w / total_w;

    float score = survival_ratio * 520.0f + combo_ratio * 340.0f;
    score += std::min(fit_3x3, 12) * 12.0f + std::min(fit_1x5 + fit_5x1, 18) * 6.0f;
    if (fit_3x3 == 0) score -= 460.0f;
    if (fit_1x5 == 0 && fit_5x1 == 0) score -= 300.0f;
    if (survival_ratio < 0.75f) score -= (0.75f - survival_ratio) * 900.0f;

    float charge_mult = (t_idx == 0) ? 1.45f : ((t_idx == 1) ? 1.20f : 0.90f);
    int ready_lines = 0;
    for (int r = 0; r < 8; ++r) {
        int cnt = popcnt64(board & ROW_MASKS[r]);
        if (cnt == 7) { score += 75.0f * charge_mult; ready_lines += 2; }
        else if (cnt == 6) { score += 42.0f * charge_mult; ready_lines += 1; }
    }
    for (int c = 0; c < 8; ++c) {
        int cnt = popcnt64(board & COL_MASKS[c]);
        if (cnt == 7) { score += 75.0f * charge_mult; ready_lines += 2; }
        else if (cnt == 6) { score += 42.0f * charge_mult; ready_lines += 1; }
    }

    if (occ == 0) score -= 240.0f;
    else if (occ < 6) score -= (6 - occ) * 35.0f;
    else if (occ >= 10 && occ <= 28 && ready_lines >= 2) score += (t_idx < 2) ? 150.0f : 110.0f;

    int pct = (int)(survival_ratio * 55.0f + combo_ratio * 45.0f + 0.5f);
    ready_pct_out = std::max(0, std::min(100, pct));
    return score;
}

static inline float evaluate_base_state(
    uint64_t board, int total_lines, int clear_steps, int max_single,
    float burst_score, float ac_bonus, int t_idx, bool streak_active,
    bool is_final, int& order_pct_out
) {
    int occ = popcnt64(board);
    float line_unit = (t_idx == 0) ? 220.0f : ((t_idx == 1) ? 330.0f : 420.0f);
    float clear_rew = (t_idx == 0) ? ((max_single >= 2) ? 160.0f : 45.0f)
                                   : ((t_idx == 1) ? 460.0f : 1850.0f);
    float no_clear_pen = (t_idx == 0) ? 0.0f
                                      : ((t_idx == 1) ? (streak_active ? 220.0f : 80.0f)
                                                      : (streak_active ? 2200.0f : 900.0f));

    float score = total_lines * line_unit + burst_score + ac_bonus;
    if (is_final) score += (clear_steps >= 1) ? clear_rew : -no_clear_pen;
    else if (board == 0) score += 900.0f;
    if (clear_steps >= 2) score += 90.0f;
    if (clear_steps == 3) score += 140.0f;

    float occ_w = (t_idx == 0) ? 14.0f : ((t_idx == 1) ? 17.0f : 20.0f);
    score -= occ * occ_w;
    if (occ > 30) { float d = (float)(occ - 30); score -= d * d * 2.2f; }

    int holes = 0, trans = 0, order_pct = 50;
    order_and_holes(board, holes, trans, order_pct);
    order_pct_out = order_pct;

    score -= holes * 40.0f;
    score -= trans * 3.6f;
    score += (order_pct - 50) * ((t_idx == 0) ? 3.2f : 2.3f);
    return score;
}

struct Placement { int ar; int ac; uint64_t mask; };

struct SearchNode {
    float score;
    uint64_t board;
    int total_lines, clear_steps, max_single;
    float burst_score, ac_bonus;
    int ac_cnt, ready_pct, order_pct, len;
    int p_idx[3], ar[3], ac[3], cleared[3];
    uint64_t board_after[3];
};

static inline uint64_t zobrist_mix(uint64_t b, int l, int c, int m) {
    uint64_t h = b ^ ((uint64_t)l * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(c * 16 + m) * 0xBF58476D1CE4E5B9ULL);
    h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27; h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

EXPORT int solve_turn_cpp(
    uint64_t board, int num_pieces, const int* pieces_rows, const int* pieces_cols,
    const uint64_t* pieces_masks, int turns_without_clear, int streak_active,
    int beam_width, int* out_moves, int* out_stats, double* out_score
) {
    if (num_pieces <= 0 || num_pieces > 3) return 0;
    int t_idx = std::max(0, std::min(2, turns_without_clear));
    bool s_act = (streak_active != 0);

    std::vector<Placement> pls[3];
    int active_idx[3], n_act = 0;
    for (int i = 0; i < num_pieces; ++i) {
        int r_cnt = pieces_rows[i], c_cnt = pieces_cols[i];
        uint64_t base = pieces_masks[i];
        if (r_cnt <= 0 || c_cnt <= 0 || r_cnt > 8 || c_cnt > 8 || base == 0) continue;
        for (int ar = 0; ar <= 8 - r_cnt; ++ar)
            for (int ac = 0; ac <= 8 - c_cnt; ++ac)
                pls[i].push_back({ar, ac, base << (ar * 8 + ac)});
        if (!pls[i].empty()) active_idx[n_act++] = i;
    }
    if (n_act == 0) return 0;

    int perms[6][3], n_perms = 0;
    if (n_act == 1) { perms[0][0] = active_idx[0]; n_perms = 1; }
    else if (n_act == 2) {
        perms[0][0] = active_idx[0]; perms[0][1] = active_idx[1];
        perms[1][0] = active_idx[1]; perms[1][1] = active_idx[0];
        n_perms = 2;
    } else {
        int a = active_idx[0], b = active_idx[1], c = active_idx[2];
        int tmp[6][3] = {{a,b,c},{a,c,b},{b,a,c},{b,c,a},{c,a,b},{c,b,a}};
        std::memcpy(perms, tmp, sizeof(tmp));
        n_perms = 6;
    }

    SearchNode best{}; best.score = -1e30f; best.len = 0;
    constexpr int HASH_SIZE = 512;
    uint64_t hash_keys[HASH_SIZE];

    for (int pm = 0; pm < n_perms; ++pm) {
        std::vector<SearchNode> beam(1);
        beam[0] = SearchNode{}; beam[0].board = board;

        for (int step = 0; step < n_act; ++step) {
            bool is_last = (step == n_act - 1);
            float step_w = (float)(n_act - step);
            int p_i = perms[pm][step];
            std::vector<SearchNode> next_beam;
            next_beam.reserve(beam.size() * pls[p_i].size());

            for (const auto& cur : beam) {
                for (const auto& pl : pls[p_i]) {
                    if ((cur.board & pl.mask) != 0) continue;
                    int cleared = 0;
                    uint64_t nxt_b = apply_move(cur.board, pl.mask, cleared);
                    int nxt_l = cur.total_lines + cleared;
                    int nxt_c = cur.clear_steps + (cleared > 0 ? 1 : 0);
                    int nxt_max_s = std::max(cur.max_single, cleared);

                    float burst = cur.burst_score;
                    if (cleared > 0) {
                        float b_scale = (t_idx == 0) ? 1.65f : 1.55f;
                        burst += (float)single_move_points(cleared) * b_scale + 12.0f * step_w;
                    }
                    bool hit_ac = (nxt_b == 0);
                    int nxt_ac_cnt = cur.ac_cnt + (hit_ac ? 1 : 0);
                    float nxt_ac_b = cur.ac_bonus + (hit_ac ? (1200.0f + 250.0f * step_w) : 0.0f);

                    int o_pct = 50;
                    float sc = evaluate_base_state(nxt_b, nxt_l, nxt_c, nxt_max_s, burst, nxt_ac_b, t_idx, s_act, is_last, o_pct);
                    sc += (step + 1) * 500.0f;

                    SearchNode nxt = cur;
                    nxt.score = sc; nxt.board = nxt_b; nxt.total_lines = nxt_l;
                    nxt.clear_steps = nxt_c; nxt.max_single = nxt_max_s;
                    nxt.burst_score = burst; nxt.ac_bonus = nxt_ac_b;
                    nxt.ac_cnt = nxt_ac_cnt; nxt.order_pct = o_pct;
                    nxt.p_idx[step] = p_i; nxt.ar[step] = pl.ar; nxt.ac[step] = pl.ac;
                    nxt.cleared[step] = cleared; nxt.board_after[step] = nxt_b;
                    nxt.len = step + 1;
                    next_beam.push_back(nxt);
                }
            }
            if (next_beam.empty()) break;

            std::sort(next_beam.begin(), next_beam.end(), [](const SearchNode& a, const SearchNode& b) { return a.score > b.score; });
            std::memset(hash_keys, 0, sizeof(hash_keys));
            std::vector<SearchNode> dedup;
            int limit = is_last ? std::min(beam_width, 64) : beam_width;
            dedup.reserve(limit);

            for (auto& cand : next_beam) {
                uint64_t hk = zobrist_mix(cand.board, cand.total_lines, cand.clear_steps, cand.max_single);
                if (hk == 0) hk = 1;
                int slot = (int)(hk & (HASH_SIZE - 1));
                bool dup = false;
                for (int probe = 0; probe < 8; ++probe) {
                    int idx = (slot + probe) & (HASH_SIZE - 1);
                    if (hash_keys[idx] == 0) { hash_keys[idx] = hk; break; }
                    if (hash_keys[idx] == hk) { dup = true; break; }
                }
                if (!dup) {
                    if (is_last) {
                        int r_pct = 0;
                        cand.score += expectimax_next_round(cand.board, t_idx, r_pct);
                        cand.ready_pct = r_pct;
                    }
                    dedup.push_back(cand);
                    if ((int)dedup.size() >= limit) break;
                }
            }
            beam = std::move(dedup);
        }
        for (const auto& cand : beam) {
            if (cand.len > best.len || (cand.len == best.len && cand.score > best.score)) best = cand;
        }
    }

    if (best.len == 0) return 0;
    int placed_blocks = 0, line_pts = 0;
    for (int s = 0; s < best.len; ++s) {
        int idx = best.p_idx[s];
        placed_blocks += popcnt64(pieces_masks[idx]);
        line_pts += single_move_points(best.cleared[s]);
        out_moves[s * 6 + 0] = idx;
        out_moves[s * 6 + 1] = best.ar[s];
        out_moves[s * 6 + 2] = best.ac[s];
        out_moves[s * 6 + 3] = best.cleared[s];
        out_moves[s * 6 + 4] = (int)(best.board_after[s] & 0xFFFFFFFFULL);
        out_moves[s * 6 + 5] = (int)((best.board_after[s] >> 32) & 0xFFFFFFFFULL);
    }
    out_stats[0] = best.len; out_stats[1] = best.total_lines;
    out_stats[2] = placed_blocks * 10 + line_pts + best.ac_cnt * 300;
    out_stats[3] = best.ready_pct; out_stats[4] = best.order_pct; out_stats[5] = best.max_single;
    *out_score = (double)best.score;
    return 1;
}
