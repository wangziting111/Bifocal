// Bifocal C++17 multi-scale prefiltering, candidate union, and Dual / Dual+AA Smith-Waterman engine.
//
// Uses AVX-512F/BW and OpenMP when available on x86-64 hosts, with exact portable scalar fallbacks
// on non-AVX-512 platforms.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define BIFOCAL_AVX512 1
#include <immintrin.h>
#else
#define BIFOCAL_AVX512 0
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int ALPHA = 32;
constexpr int POS_BITS = 12;
constexpr int POS_MAX_LEN = 1 << POS_BITS;
constexpr uint32_t POS_MASK = (1u << POS_BITS) - 1u;
constexpr uint64_t MAX_SEQ_ID = 1ull << (32 - POS_BITS);
constexpr int16_t SAT_LIMIT = 30000;

using Candidate = std::pair<int, int>;  // (target_length, original_slot)

struct SeedIndex {
  int k_slots = 4;
  int span = 3;
  int target_stride = 2;
  uint32_t n_buckets = 0;
  int slot_chan[5] = {0};
  int slot_off[5] = {0};
  int nt = 0;
  std::vector<uint32_t> bucket_offs;
  std::vector<uint32_t> entries;  // packed (seq_id << 12) | pos
};

struct NeighborEntry {
  uint8_t tok;
  float score;
};

struct SlotTable {
  NeighborEntry sorted[ALPHA][ALPHA];
  float max_score[ALPHA];
  float self_score[ALPHA];
};

inline void build_slot_table(const float* mat, float scale, SlotTable& st) {
  for (int a = 0; a < ALPHA; ++a) {
    st.self_score[a] = mat[a * ALPHA + a] * scale;
    for (int b = 0; b < ALPHA; ++b) {
      st.sorted[a][b] = {static_cast<uint8_t>(b), mat[a * ALPHA + b] * scale};
    }
    std::sort(st.sorted[a], st.sorted[a] + ALPHA,
              [](const NeighborEntry& x, const NeighborEntry& y) { return x.score > y.score; });
    st.max_score[a] = st.sorted[a][0].score;
  }
}

struct ScoredSeed {
  float score;
  uint32_t code;
};

struct MinSeedCmp {
  bool operator()(const ScoredSeed& a, const ScoredSeed& b) const { return a.score > b.score; }
};

inline void gen_neighbors_heap(
    int depth, int k_slots, uint32_t cur_code, float cur_score, float& thr,
    const uint8_t* q_toks, const SlotTable* const* slot_tabs, const float* rem_max,
    int max_out, std::vector<ScoredSeed>& heap) {
  const SlotTable& st = *slot_tabs[depth];
  const NeighborEntry* row = st.sorted[q_toks[depth]];
  const float tail = (depth + 1 < k_slots) ? rem_max[depth + 1] : 0.0f;

  for (int r = 0; r < ALPHA; ++r) {
    float next_score = cur_score + row[r].score;
    if (next_score + tail < thr) break;
    if (static_cast<int>(heap.size()) == max_out && next_score + tail <= heap[0].score) break;
    uint32_t next_code = (cur_code << 5) | static_cast<uint32_t>(row[r].tok);
    if (depth + 1 == k_slots) {
      if (static_cast<int>(heap.size()) < max_out) {
        heap.push_back({next_score, next_code});
        std::push_heap(heap.begin(), heap.end(), MinSeedCmp{});
        if (static_cast<int>(heap.size()) == max_out) {
          thr = std::max(thr, heap[0].score);
        }
      } else if (next_score > heap[0].score) {
        std::pop_heap(heap.begin(), heap.end(), MinSeedCmp{});
        heap.back() = {next_score, next_code};
        std::push_heap(heap.begin(), heap.end(), MinSeedCmp{});
        thr = std::max(thr, heap[0].score);
      }
    } else {
      gen_neighbors_heap(depth + 1, k_slots, next_code, next_score, thr,
                         q_toks, slot_tabs, rem_max, max_out, heap);
    }
  }
}

inline float ungapped_diag_score(
    const uint8_t* q1, const uint8_t* q2, int lq,
    const uint8_t* t1, const uint8_t* t2, int lt,
    int diag, const float* m1, const float* m2s) {
  int i0 = std::max(0, -diag);
  int i1 = std::min(lq, lt - diag);
  float cur = 0.0f, best = 0.0f;
  for (int i = i0; i < i1; ++i) {
    int j = i + diag;
    float s = m1[q1[i] * ALPHA + t1[j]] + m2s[q2[i] * ALPHA + t2[j]];
    cur += s;
    if (cur < 0.0f) cur = 0.0f;
    if (cur > best) best = cur;
  }
  return best;
}

inline uint32_t encode_seed(const SeedIndex& idx, const uint8_t* s1, const uint8_t* s2, int pos) {
  uint32_t code = 0;
  for (int s = 0; s < idx.k_slots; ++s) {
    uint8_t tok = (idx.slot_chan[s] == 0) ? s1[pos + idx.slot_off[s]] : s2[pos + idx.slot_off[s]];
    code = (code << 5) | static_cast<uint32_t>(tok & 31u);
  }
  return code;
}

inline void scan_index_for_query(
    const SeedIndex& idx,
    const uint8_t* q1, const uint8_t* q2, int lq,
    const uint8_t* t1, const uint8_t* t2, const int64_t* to,
    const float* m1, const float* m2s,
    const SlotTable& tab_z1, const SlotTable& tab_z2,
    float abs_thr, float rel_drop, int max_neighbors, int max_bucket_len,
    int min_hits, int diag_band, int query_stride,
    uint32_t gen,
    std::vector<uint32_t>& stamp,
    std::vector<int32_t>& d1_arr,
    std::vector<int32_t>& d2_arr,
    std::vector<int32_t>& last_ext_d,
    std::vector<uint8_t>& ext_flag,
    std::vector<float>& best_sc,
    std::vector<uint32_t>& touched,
    std::vector<uint32_t>& neighbor_buf,
    uint64_t& stat_lookups,
    uint64_t& stat_entries,
    uint64_t& stat_ext) {
  if (lq <= idx.span) return;
  const SlotTable* slot_tabs[5];
  for (int s = 0; s < idx.k_slots; ++s) {
    slot_tabs[s] = (idx.slot_chan[s] == 0) ? &tab_z1 : &tab_z2;
  }

  uint8_t q_toks[5];
  float rem_max[6];
  rem_max[idx.k_slots] = 0.0f;

  for (int qpos = 0; qpos <= lq - 1 - idx.span; qpos += query_stride) {
    float self_sum = 0.0f;
    for (int s = 0; s < idx.k_slots; ++s) {
      q_toks[s] = (idx.slot_chan[s] == 0) ? q1[qpos + idx.slot_off[s]] : q2[qpos + idx.slot_off[s]];
      self_sum += slot_tabs[s]->self_score[q_toks[s]];
    }
    for (int s = idx.k_slots - 1; s >= 0; --s) {
      rem_max[s] = rem_max[s + 1] + slot_tabs[s]->max_score[q_toks[s]];
    }
    float thr = abs_thr;
    if (rel_drop >= 0.0f) {
      thr = std::max(abs_thr, self_sum - rel_drop);
    }

    neighbor_buf.clear();
    if (max_neighbors <= 1) {
      neighbor_buf.push_back(encode_seed(idx, q1, q2, qpos));
    } else {
      thread_local std::vector<ScoredSeed> heap_buf;
      heap_buf.clear();
      if (static_cast<int>(heap_buf.capacity()) < max_neighbors) heap_buf.reserve(max_neighbors);
      float dyn_thr = thr;
      gen_neighbors_heap(0, idx.k_slots, 0u, 0.0f, dyn_thr, q_toks, slot_tabs, rem_max,
                         max_neighbors, heap_buf);
      for (const auto& sc : heap_buf) neighbor_buf.push_back(sc.code);
    }

    for (uint32_t code : neighbor_buf) {
      uint32_t b0 = idx.bucket_offs[code];
      uint32_t b1 = idx.bucket_offs[code + 1];
      uint32_t blen = b1 - b0;
      if (blen == 0 || static_cast<int>(blen) > max_bucket_len) continue;
      stat_lookups++;
      stat_entries += blen;

      constexpr int32_t DIAG_UNSET = std::numeric_limits<int32_t>::max();
      const uint32_t* ptr = idx.entries.data() + b0;
      for (uint32_t p = 0; p < blen; ++p) {
        uint32_t e = ptr[p];
        uint32_t sid = e >> POS_BITS;
        int tpos = static_cast<int>(e & POS_MASK);
        int32_t diag = static_cast<int32_t>(tpos - qpos);

        // Two-slot per-target diagonal history (L2-resident bounded double-hit tracker).
        bool trigger = false;
        if (stamp[sid] != gen) {
          stamp[sid] = gen;
          d1_arr[sid] = diag;
          d2_arr[sid] = DIAG_UNSET;
          last_ext_d[sid] = DIAG_UNSET;
          ext_flag[sid] = 0;
          best_sc[sid] = -1.0f;
          if (min_hits <= 1) trigger = true;
        } else {
          if (min_hits <= 1) {
            if (last_ext_d[sid] == DIAG_UNSET ||
                std::llabs(static_cast<int64_t>(diag) - static_cast<int64_t>(last_ext_d[sid])) > diag_band) {
              trigger = true;
            }
          } else {
            if (std::llabs(static_cast<int64_t>(diag) - static_cast<int64_t>(d1_arr[sid])) <= diag_band ||
                (d2_arr[sid] != DIAG_UNSET &&
                 std::llabs(static_cast<int64_t>(diag) - static_cast<int64_t>(d2_arr[sid])) <= diag_band)) {
              if (last_ext_d[sid] == DIAG_UNSET ||
                  std::llabs(static_cast<int64_t>(diag) - static_cast<int64_t>(last_ext_d[sid])) > diag_band) {
                trigger = true;
              }
            } else {
              d2_arr[sid] = d1_arr[sid];
              d1_arr[sid] = diag;
            }
          }
        }

        if (trigger) {
          last_ext_d[sid] = diag;
          int64_t ts = to[sid];
          int lt = static_cast<int>(to[sid + 1] - ts);
          float sc = ungapped_diag_score(q1, q2, lq, t1 + ts, t2 + ts, lt, diag, m1, m2s);
          stat_ext++;
          if (ext_flag[sid] == 0) {
            ext_flag[sid] = 1;
            best_sc[sid] = sc;
            touched.push_back(sid);
          } else if (sc > best_sc[sid]) {
            best_sc[sid] = sc;
          }
        }
      }
    }
  }
}

inline int16_t sat_add_i16(int16_t a, int16_t b) {
  int v = static_cast<int>(a) + static_cast<int>(b);
  return static_cast<int16_t>(std::clamp(v, -32768, 32767));
}

inline int16_t sat_sub_i16(int16_t a, int16_t b) {
  int v = static_cast<int>(a) - static_cast<int>(b);
  return static_cast<int16_t>(std::clamp(v, -32768, 32767));
}

template <bool UseThird>
inline float score_pair_scalar_f32(
    const uint8_t* sq1, const uint8_t* sq2, const uint8_t* sq3, int lq,
    const uint8_t* st1, const uint8_t* st2, const uint8_t* st3, int lt,
    const float* m1, const float* m2s, const float* m3, float go, float ge) {
  const float neg = -std::numeric_limits<float>::infinity();
  std::vector<float> h(lt, 0.0f), v(lt, neg);
  float best = 0.0f;
  for (int i = 0; i < lq; ++i) {
    const float* r1 = m1 + sq1[i] * ALPHA;
    const float* r2 = m2s + sq2[i] * ALPHA;
    const float* r3 = UseThird ? (m3 + sq3[i] * ALPHA) : nullptr;
    float left = 0.0f, diag = 0.0f, horiz = neg;
    for (int j = 0; j < lt; ++j) {
      float up = h[j];
      float sub = r1[st1[j]] + r2[st2[j]];
      if constexpr (UseThird) sub += r3[st3[j]];
      float vert = std::max(up - go, v[j] - ge);
      horiz = std::max(left - go, horiz - ge);
      left = std::max(0.0f, std::max(diag + sub, std::max(horiz, vert)));
      h[j] = left;
      v[j] = vert;
      if (left > best) best = left;
      diag = up;
    }
  }
  return best;
}

#if BIFOCAL_AVX512

constexpr int FP32_LANES = 16;

template <bool UseThird>
struct Fp32Workspace {
  std::vector<uint8_t> strip1, strip2, strip3;
  std::vector<uint16_t> valid_mask;
  std::vector<float> h, v;

  void score(
      const uint8_t* sq1, const uint8_t* sq2, const uint8_t* sq3, int lq,
      const uint8_t* t1, const uint8_t* t2, const uint8_t* t3, const int64_t* to,
      const int32_t* cids, const Candidate* order, int k_cnt,
      const float* m1, const float* m2s, const float* m3, float go, float ge, float* out_row) {
    constexpr int lanes = FP32_LANES;
    const float neg = -std::numeric_limits<float>::infinity();
    const __m512 zero = _mm512_setzero_ps();
    const __m512 open = _mm512_set1_ps(go);
    const __m512 ext = _mm512_set1_ps(ge);
    const __m512 lowest = _mm512_set1_ps(neg);
    alignas(64) float lane_out[lanes];

    for (int base = 0; base < k_cnt; base += lanes) {
      int n = std::min(lanes, k_cnt - base);
      int max_len = order[base].first;
      int lane_sid[lanes], lane_len[lanes], lane_orig_c[lanes];
      for (int k = 0; k < n; ++k) {
        int orig_c = order[base + k].second;
        lane_orig_c[k] = orig_c;
        lane_sid[k] = cids[orig_c];
        lane_len[k] = order[base + k].first;
      }
      for (int k = n; k < lanes; ++k) {
        lane_sid[k] = -1;
        lane_len[k] = 0;
      }

      strip1.resize(static_cast<size_t>(max_len) * lanes);
      strip2.resize(static_cast<size_t>(max_len) * lanes);
      if constexpr (UseThird) strip3.resize(static_cast<size_t>(max_len) * lanes);
      valid_mask.resize(max_len);
      for (int j = 0; j < max_len; ++j) {
        uint16_t vm = 0;
        uint8_t* p1 = strip1.data() + static_cast<size_t>(j) * lanes;
        uint8_t* p2 = strip2.data() + static_cast<size_t>(j) * lanes;
        uint8_t* p3 = UseThird ? (strip3.data() + static_cast<size_t>(j) * lanes) : nullptr;
        for (int k = 0; k < n; ++k) {
          if (j < lane_len[k]) {
            int64_t off = to[lane_sid[k]] + j;
            p1[k] = t1[off];
            p2[k] = t2[off];
            if constexpr (UseThird) p3[k] = t3[off];
            vm |= static_cast<uint16_t>(1u << k);
          } else {
            p1[k] = p2[k] = 0;
            if constexpr (UseThird) p3[k] = 0;
          }
        }
        for (int k = n; k < lanes; ++k) {
          p1[k] = p2[k] = 0;
          if constexpr (UseThird) p3[k] = 0;
        }
        valid_mask[j] = vm;
      }

      h.assign(static_cast<size_t>(max_len) * lanes, 0.0f);
      v.assign(static_cast<size_t>(max_len) * lanes, neg);
      __m512 best = zero;

      for (int i = 0; i < lq; ++i) {
        const float* r1 = m1 + sq1[i] * ALPHA;
        const float* r2 = m2s + sq2[i] * ALPHA;
        const __m512 r1_lo = _mm512_loadu_ps(r1);
        const __m512 r1_hi = _mm512_loadu_ps(r1 + 16);
        const __m512 r2_lo = _mm512_loadu_ps(r2);
        const __m512 r2_hi = _mm512_loadu_ps(r2 + 16);
        __m512 r3_lo = zero, r3_hi = zero;
        if constexpr (UseThird) {
          const float* r3 = m3 + sq3[i] * ALPHA;
          r3_lo = _mm512_loadu_ps(r3);
          r3_hi = _mm512_loadu_ps(r3 + 16);
        }

        __m512 left = zero, diag = zero, horiz = lowest;
        for (int j = 0; j < max_len; ++j) {
          size_t off = static_cast<size_t>(j) * lanes;
          __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strip1.data() + off));
          __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strip2.data() + off));
          __m512 s1 = _mm512_permutex2var_ps(r1_lo, _mm512_cvtepu8_epi32(b1), r1_hi);
          __m512 s2 = _mm512_permutex2var_ps(r2_lo, _mm512_cvtepu8_epi32(b2), r2_hi);
          __m512 sub;
          if constexpr (UseThird) {
            __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strip3.data() + off));
            __m512 s3 = _mm512_permutex2var_ps(r3_lo, _mm512_cvtepu8_epi32(b3), r3_hi);
            sub = _mm512_mask_add_ps(lowest, static_cast<__mmask16>(valid_mask[j]),
                                     _mm512_add_ps(s1, s2), s3);
          } else {
            sub = _mm512_mask_add_ps(lowest, static_cast<__mmask16>(valid_mask[j]), s1, s2);
          }

          __m512 up = _mm512_loadu_ps(h.data() + off);
          __m512 vert = _mm512_max_ps(_mm512_sub_ps(up, open),
                                      _mm512_sub_ps(_mm512_loadu_ps(v.data() + off), ext));
          horiz = _mm512_max_ps(_mm512_sub_ps(left, open), _mm512_sub_ps(horiz, ext));
          left = _mm512_max_ps(zero, _mm512_max_ps(_mm512_add_ps(diag, sub),
                                                   _mm512_max_ps(horiz, vert)));
          _mm512_storeu_ps(h.data() + off, left);
          _mm512_storeu_ps(v.data() + off, vert);
          best = _mm512_max_ps(best, left);
          diag = up;
        }
      }

      _mm512_store_ps(lane_out, best);
      for (int k = 0; k < n; ++k) {
        out_row[lane_orig_c[k]] = lane_out[k];
      }
    }
  }
};

template <bool UseThird>
inline void score_query_cands_i16_impl(
    const uint8_t* sq1, const uint8_t* sq2, const uint8_t* sq3, int lq,
    const uint8_t* t1, const uint8_t* t2, const uint8_t* t3, const int64_t* to,
    const int32_t* cids, int k_cnt,
    const int16_t* m1_q, const int16_t* m2_q, const int16_t* m3_q, int16_t go_q, int16_t ge_q,
    float inv_scale, const float* m1_f32, const float* m2s_f32, const float* m3_f32,
    float go_f32, float ge_f32,
    std::vector<Candidate>& order,
    std::vector<uint8_t>& strip1, std::vector<uint8_t>& strip2, std::vector<uint8_t>& strip3,
    std::vector<uint32_t>& valid_mask,
    std::vector<int16_t>& h, std::vector<int16_t>& v,
    float* out_row, uint64_t& n_fallbacks) {
  constexpr int lanes = 32;

  order.clear();
  for (int c = 0; c < k_cnt; ++c) {
    int sid = cids[c];
    order.emplace_back(static_cast<int>(to[sid + 1] - to[sid]), c);
  }
  std::sort(order.begin(), order.end(),
            [](const Candidate& a, const Candidate& b) { return a.first > b.first; });

  const __m512i zero = _mm512_setzero_si512();
  const __m512i open = _mm512_set1_epi16(go_q);
  const __m512i ext = _mm512_set1_epi16(ge_q);
  alignas(64) int16_t lane_out[lanes];
  int saturated = 0;

  for (int base = 0; base < k_cnt; base += lanes) {
    int n = std::min(lanes, k_cnt - base);
    int max_len = order[base].first;
    int lane_sid[lanes], lane_len[lanes], lane_orig_c[lanes];
    for (int k = 0; k < n; ++k) {
      int orig_c = order[base + k].second;
      lane_orig_c[k] = orig_c;
      lane_sid[k] = cids[orig_c];
      lane_len[k] = order[base + k].first;
    }
    for (int k = n; k < lanes; ++k) {
      lane_sid[k] = -1;
      lane_len[k] = 0;
    }

    strip1.resize(static_cast<size_t>(max_len) * lanes);
    strip2.resize(static_cast<size_t>(max_len) * lanes);
    if constexpr (UseThird) strip3.resize(static_cast<size_t>(max_len) * lanes);
    valid_mask.assign(max_len, 0u);
    for (int j = 0; j < max_len; ++j) {
      uint32_t vm = 0;
      uint8_t* p1 = strip1.data() + static_cast<size_t>(j) * lanes;
      uint8_t* p2 = strip2.data() + static_cast<size_t>(j) * lanes;
      uint8_t* p3 = UseThird ? (strip3.data() + static_cast<size_t>(j) * lanes) : nullptr;
      for (int k = 0; k < n; ++k) {
        if (j < lane_len[k]) {
          int64_t off = to[lane_sid[k]] + j;
          p1[k] = t1[off];
          p2[k] = t2[off];
          if constexpr (UseThird) p3[k] = t3[off];
          vm |= (1u << k);
        } else {
          p1[k] = p2[k] = 0;
          if constexpr (UseThird) p3[k] = 0;
        }
      }
      for (int k = n; k < lanes; ++k) {
        p1[k] = p2[k] = 0;
        if constexpr (UseThird) p3[k] = 0;
      }
      valid_mask[j] = vm;
    }

    h.assign(static_cast<size_t>(max_len) * lanes, 0);
    v.assign(static_cast<size_t>(max_len) * lanes, 0);
    __m512i best = zero;

    for (int i = 0; i < lq; ++i) {
      const __m512i r1_row = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(m1_q + sq1[i] * ALPHA));
      const __m512i r2_row = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(m2_q + sq2[i] * ALPHA));
      __m512i r3_row = zero;
      if constexpr (UseThird) {
        r3_row = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(m3_q + sq3[i] * ALPHA));
      }

      __m512i left = zero, diag = zero, horiz = zero;
      for (int j = 0; j < max_len; ++j) {
        size_t off = static_cast<size_t>(j) * lanes;
        __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(strip1.data() + off));
        __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(strip2.data() + off));
        __m512i s1 = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(b1), r1_row);
        __m512i s2 = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(b2), r2_row);
        __m512i sub = _mm512_adds_epi16(s1, s2);
        if constexpr (UseThird) {
          __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(strip3.data() + off));
          __m512i s3 = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(b3), r3_row);
          sub = _mm512_adds_epi16(sub, s3);
        }

        __m512i up = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(h.data() + off));
        __m512i v_prev = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(v.data() + off));
        __m512i vert = _mm512_max_epi16(zero, _mm512_max_epi16(_mm512_subs_epi16(up, open),
                                                               _mm512_subs_epi16(v_prev, ext)));
        horiz = _mm512_max_epi16(zero, _mm512_max_epi16(_mm512_subs_epi16(left, open),
                                                        _mm512_subs_epi16(horiz, ext)));
        __m512i cand = _mm512_max_epi16(_mm512_adds_epi16(diag, sub), _mm512_max_epi16(horiz, vert));
        left = _mm512_maskz_max_epi16(static_cast<__mmask32>(valid_mask[j]), zero, cand);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(h.data() + off), left);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(v.data() + off), vert);
        best = _mm512_max_epi16(best, left);
        diag = up;
      }
    }

    _mm512_store_si512(reinterpret_cast<__m512i*>(lane_out), best);
    for (int k = 0; k < n; ++k) {
      if (lane_out[k] >= SAT_LIMIT) {
        order[saturated++] = order[base + k];
      } else {
        out_row[lane_orig_c[k]] = static_cast<float>(lane_out[k]) * inv_scale;
      }
    }
  }

  n_fallbacks += saturated;
  for (int base = 0; base < saturated; base += FP32_LANES) {
    const int n = std::min(FP32_LANES, saturated - base);
    std::array<Candidate, FP32_LANES> block;
    std::copy_n(order.data() + base, n, block.data());
    #pragma omp task firstprivate(block, n, sq1, sq2, sq3, lq, t1, t2, t3, to, cids, m1_f32, m2s_f32, m3_f32, go_f32, ge_f32, out_row)
    {
      thread_local Fp32Workspace<UseThird> workspace;
      workspace.score(sq1, sq2, sq3, lq, t1, t2, t3, to, cids, block.data(), n,
                      m1_f32, m2s_f32, m3_f32, go_f32, ge_f32, out_row);
    }
  }
}

#else

template <bool UseThird>
inline void score_query_cands_i16_scalar(
    const uint8_t* sq1, const uint8_t* sq2, const uint8_t* sq3, int lq,
    const uint8_t* t1, const uint8_t* t2, const uint8_t* t3, const int64_t* to,
    const int32_t* cids, int k_cnt,
    const int16_t* m1_q, const int16_t* m2_q, const int16_t* m3_q, int16_t go_q, int16_t ge_q,
    float inv_scale, const float* m1_f32, const float* m2s_f32, const float* m3_f32,
    float go_f32, float ge_f32,
    std::vector<int16_t>& h, std::vector<int16_t>& v,
    float* out_row, uint64_t& n_fallbacks) {
  for (int c = 0; c < k_cnt; ++c) {
    int sid = cids[c];
    int64_t ts = to[sid];
    int lt = static_cast<int>(to[sid + 1] - ts);
    const uint8_t* st1 = t1 + ts;
    const uint8_t* st2 = t2 + ts;
    const uint8_t* st3 = UseThird ? (t3 + ts) : nullptr;
    h.assign(lt, 0);
    v.assign(lt, 0);
    int16_t best = 0;
    for (int i = 0; i < lq; ++i) {
      const int16_t* r1 = m1_q + sq1[i] * ALPHA;
      const int16_t* r2 = m2_q + sq2[i] * ALPHA;
      const int16_t* r3 = UseThird ? (m3_q + sq3[i] * ALPHA) : nullptr;
      int16_t left = 0, diag = 0, horiz = 0;
      for (int j = 0; j < lt; ++j) {
        int16_t up = h[j];
        int16_t sub = sat_add_i16(r1[st1[j]], r2[st2[j]]);
        if constexpr (UseThird) sub = sat_add_i16(sub, r3[st3[j]]);
        int16_t vert = std::max<int16_t>(0, std::max(sat_sub_i16(up, go_q), sat_sub_i16(v[j], ge_q)));
        horiz = std::max<int16_t>(0, std::max(sat_sub_i16(left, go_q), sat_sub_i16(horiz, ge_q)));
        int16_t cand = std::max(sat_add_i16(diag, sub), std::max(horiz, vert));
        left = std::max<int16_t>(0, cand);
        h[j] = left;
        v[j] = vert;
        if (left > best) best = left;
        diag = up;
      }
    }
    if (best >= SAT_LIMIT) {
      out_row[c] = score_pair_scalar_f32<UseThird>(
          sq1, sq2, sq3, lq, st1, st2, st3, lt, m1_f32, m2s_f32, m3_f32, go_f32, ge_f32);
      n_fallbacks++;
    } else {
      out_row[c] = static_cast<float>(best) * inv_scale;
    }
  }
}

#endif

template <bool UseThird>
void score_cands_i16_driver(
    const uint8_t* q1, const uint8_t* q2, const uint8_t* q3, const int64_t* qo, int nq,
    const uint8_t* t1, const uint8_t* t2, const uint8_t* t3, const int64_t* to,
    const int32_t* cand_ids, const int32_t* cand_counts, int max_k,
    const float* m1, const float* m2s, const float* m3, float go, float ge,
    float scale, float* out_scores, uint64_t* out_n_fallbacks) {
  if (!(scale > 0.0f) || !std::isfinite(scale)) {
    if (out_n_fallbacks) *out_n_fallbacks = 0;
    return;
  }
  alignas(64) int16_t m1_q[ALPHA * ALPHA];
  alignas(64) int16_t m2_q[ALPHA * ALPHA];
  alignas(64) int16_t m3_q[ALPHA * ALPHA];
  for (int i = 0; i < ALPHA * ALPHA; ++i) {
    m1_q[i] = static_cast<int16_t>(std::lrint(m1[i] * scale));
    m2_q[i] = static_cast<int16_t>(std::lrint(m2s[i] * scale));
    m3_q[i] = UseThird ? static_cast<int16_t>(std::lrint(m3[i] * scale)) : 0;
  }
  const int16_t go_q = static_cast<int16_t>(std::lrint(go * scale));
  const int16_t ge_q = static_cast<int16_t>(std::lrint(ge * scale));
  const float inv_scale = 1.0f / scale;

  uint64_t total_fb = 0;
  #pragma omp parallel reduction(+:total_fb)
  {
#if BIFOCAL_AVX512
    std::vector<Candidate> order;
    order.reserve(max_k);
    std::vector<uint8_t> strip1, strip2, strip3;
    std::vector<uint32_t> valid_mask;
#endif
    std::vector<int16_t> h, v;

    #pragma omp for schedule(dynamic, 1)
    for (int qi = 0; qi < nq; ++qi) {
      int k_cnt = cand_counts[qi];
      if (k_cnt <= 0) continue;
      int64_t qs = qo[qi];
      int lq = static_cast<int>(qo[qi + 1] - qs);
      const uint8_t* sq3 = UseThird ? (q3 + qs) : nullptr;
#if BIFOCAL_AVX512
      score_query_cands_i16_impl<UseThird>(
          q1 + qs, q2 + qs, sq3, lq, t1, t2, t3, to,
          cand_ids + static_cast<int64_t>(qi) * max_k, k_cnt,
          m1_q, m2_q, m3_q, go_q, ge_q, inv_scale, m1, m2s, m3, go, ge,
          order, strip1, strip2, strip3, valid_mask, h, v,
          out_scores + static_cast<int64_t>(qi) * max_k, total_fb);
#else
      score_query_cands_i16_scalar<UseThird>(
          q1 + qs, q2 + qs, sq3, lq, t1, t2, t3, to,
          cand_ids + static_cast<int64_t>(qi) * max_k, k_cnt,
          m1_q, m2_q, m3_q, go_q, ge_q, inv_scale, m1, m2s, m3, go, ge,
          h, v, out_scores + static_cast<int64_t>(qi) * max_k, total_fb);
#endif
    }
  }
  if (out_n_fallbacks) *out_n_fallbacks = total_fb;
}

}  // namespace

extern "C" void set_num_threads(int threads) {
#ifdef _OPENMP
  omp_set_num_threads(threads);
#else
  (void)threads;
#endif
}

extern "C" void* build_seed_index(
    const uint8_t* t1, const uint8_t* t2, const int64_t* to, int nt,
    int k_slots, const int* slot_chan, const int* slot_off,
    int target_stride, int skip_homopolymer,
    uint64_t* out_n_entries, uint64_t* out_mem_bytes) {
  if (nt < 0 || static_cast<uint64_t>(nt) > MAX_SEQ_ID) {
    std::fprintf(stderr,
                 "[Bifocal build_seed_index] ERROR: nt=%d exceeds 20-bit sequence ID limit (%llu).\n",
                 nt, static_cast<unsigned long long>(MAX_SEQ_ID));
    return nullptr;
  }
  auto* idx = new SeedIndex();
  idx->k_slots = k_slots;
  idx->target_stride = std::max(1, target_stride);
  idx->nt = nt;
  idx->n_buckets = 1u << (5 * k_slots);
  idx->span = 0;
  for (int s = 0; s < k_slots; ++s) {
    idx->slot_chan[s] = slot_chan[s];
    idx->slot_off[s] = slot_off[s];
    if (slot_off[s] > idx->span) idx->span = slot_off[s];
  }

  idx->bucket_offs.assign(static_cast<size_t>(idx->n_buckets) + 1, 0u);
  std::vector<uint32_t> counts(idx->n_buckets, 0u);
  uint64_t n_truncated_seqs = 0;

  #pragma omp parallel for schedule(dynamic, 512) reduction(+:n_truncated_seqs)
  for (int sid = 0; sid < nt; ++sid) {
    int64_t start = to[sid];
    int len = static_cast<int>(to[sid + 1] - start);
    if (len - idx->span > POS_MAX_LEN) n_truncated_seqs++;
    int limit = std::min(len - idx->span, POS_MAX_LEN);
    const uint8_t* s1 = t1 + start;
    const uint8_t* s2 = t2 + start;
    for (int pos = 0; pos < limit; pos += idx->target_stride) {
      if (pos >= POS_MAX_LEN) break;
      if (skip_homopolymer) {
        uint8_t first = (idx->slot_chan[0] == 0) ? s1[pos + idx->slot_off[0]] : s2[pos + idx->slot_off[0]];
        bool all_same = true;
        for (int s = 1; s < k_slots; ++s) {
          uint8_t tk = (idx->slot_chan[s] == 0) ? s1[pos + idx->slot_off[s]] : s2[pos + idx->slot_off[s]];
          if (tk != first) { all_same = false; break; }
        }
        if (all_same) continue;
      }
      uint32_t code = encode_seed(*idx, s1, s2, pos);
      #pragma omp atomic
      counts[code]++;
    }
  }
  if (n_truncated_seqs > 0) {
    std::fprintf(stderr,
                 "[Bifocal build_seed_index] WARNING: %llu target sequence(s) exceed 12-bit "
                 "position packing (%d); positions >= %d were skipped.\n",
                 static_cast<unsigned long long>(n_truncated_seqs), POS_MAX_LEN, POS_MAX_LEN);
  }

  uint64_t total = 0;
  for (uint32_t b = 0; b < idx->n_buckets; ++b) {
    idx->bucket_offs[b] = static_cast<uint32_t>(total);
    total += counts[b];
  }
  idx->bucket_offs[idx->n_buckets] = static_cast<uint32_t>(total);
  idx->entries.resize(total);

  std::vector<uint32_t> cursors(idx->bucket_offs.begin(), idx->bucket_offs.begin() + idx->n_buckets);
  #pragma omp parallel for schedule(dynamic, 512)
  for (int sid = 0; sid < nt; ++sid) {
    int64_t start = to[sid];
    int len = static_cast<int>(to[sid + 1] - start);
    int limit = std::min(len - idx->span, POS_MAX_LEN);
    const uint8_t* s1 = t1 + start;
    const uint8_t* s2 = t2 + start;
    uint32_t sid_shifted = static_cast<uint32_t>(sid) << POS_BITS;
    for (int pos = 0; pos < limit; pos += idx->target_stride) {
      if (pos >= POS_MAX_LEN) break;
      if (skip_homopolymer) {
        uint8_t first = (idx->slot_chan[0] == 0) ? s1[pos + idx->slot_off[0]] : s2[pos + idx->slot_off[0]];
        bool all_same = true;
        for (int s = 1; s < k_slots; ++s) {
          uint8_t tk = (idx->slot_chan[s] == 0) ? s1[pos + idx->slot_off[s]] : s2[pos + idx->slot_off[s]];
          if (tk != first) { all_same = false; break; }
        }
        if (all_same) continue;
      }
      uint32_t code = encode_seed(*idx, s1, s2, pos);
      uint32_t dst;
      #pragma omp atomic capture
      dst = cursors[code]++;
      idx->entries[dst] = sid_shifted | (static_cast<uint32_t>(pos) & POS_MASK);
    }
  }

  if (out_n_entries) *out_n_entries = total;
  if (out_mem_bytes) {
    *out_mem_bytes = idx->bucket_offs.size() * sizeof(uint32_t) + idx->entries.size() * sizeof(uint32_t);
  }
  return static_cast<void*>(idx);
}

extern "C" void free_seed_index(void* ptr) {
  delete static_cast<SeedIndex*>(ptr);
}

// Parameter-free posting-list cutoff B* = sum(n_b^2) / sum(n_b).
extern "C" int compute_b_star(
    void* ptr,
    double* out_b_star_exact,
    uint64_t* out_dropped_buckets,
    uint64_t* out_nonempty_buckets,
    uint64_t* out_dropped_entries,
    uint64_t* out_total_entries,
    double* out_dropped_work_frac) {
  const SeedIndex* idx = static_cast<const SeedIndex*>(ptr);
  const uint32_t nb = idx->n_buckets;
  double sum_n = 0.0, sum_n2 = 0.0;
  uint64_t nonempty = 0;
  for (uint32_t b = 0; b < nb; ++b) {
    uint32_t blen = idx->bucket_offs[b + 1] - idx->bucket_offs[b];
    if (blen > 0) {
      nonempty++;
      double d = static_cast<double>(blen);
      sum_n += d;
      sum_n2 += d * d;
    }
  }
  double b_star = (sum_n > 0.0) ? (sum_n2 / sum_n) : 0.0;
  int cutoff = static_cast<int>(std::floor(b_star));
  uint64_t drop_b = 0, drop_e = 0;
  double drop_w = 0.0;
  for (uint32_t b = 0; b < nb; ++b) {
    uint32_t blen = idx->bucket_offs[b + 1] - idx->bucket_offs[b];
    if (static_cast<int>(blen) > cutoff) {
      drop_b++;
      drop_e += blen;
      double d = static_cast<double>(blen);
      drop_w += d * d;
    }
  }
  if (out_b_star_exact) *out_b_star_exact = b_star;
  if (out_dropped_buckets) *out_dropped_buckets = drop_b;
  if (out_nonempty_buckets) *out_nonempty_buckets = nonempty;
  if (out_dropped_entries) *out_dropped_entries = drop_e;
  if (out_total_entries) *out_total_entries = static_cast<uint64_t>(sum_n);
  if (out_dropped_work_frac) *out_dropped_work_frac = (sum_n2 > 0.0) ? (drop_w / sum_n2) : 0.0;
  return cutoff;
}

extern "C" void prefilter_queries(
    void* idx_ptr,
    const uint8_t* q1, const uint8_t* q2, const int64_t* qo, int nq,
    const uint8_t* t1, const uint8_t* t2, const int64_t* to, int nt,
    const float* m1, const float* m2_raw, float w2_sw,
    float w2_seed, float abs_thr, float rel_drop, int max_nbr, int max_bkt,
    int min_hits, int diag_band, int query_stride, int top_k,
    int32_t* out_cands, float* out_scores, int32_t* out_counts,
    uint64_t* out_stats) {
  const SeedIndex* idx = static_cast<const SeedIndex*>(idx_ptr);

  float m2s[ALPHA * ALPHA];
  for (int i = 0; i < ALPHA * ALPHA; ++i) m2s[i] = m2_raw[i] * w2_sw;

  SlotTable tab_z1, tab_z2;
  build_slot_table(m1, 1.0f, tab_z1);
  build_slot_table(m2_raw, w2_seed, tab_z2);

  uint64_t tot_lookups = 0, tot_entries = 0, tot_ext = 0, tot_touched = 0;

  #pragma omp parallel reduction(+:tot_lookups,tot_entries,tot_ext,tot_touched)
  {
    constexpr int32_t DIAG_UNSET = std::numeric_limits<int32_t>::max();
    std::vector<uint32_t> stamp(nt, 0u);
    std::vector<int32_t> d1_arr(nt, 0);
    std::vector<int32_t> d2_arr(nt, DIAG_UNSET);
    std::vector<int32_t> last_ext_d(nt, DIAG_UNSET);
    std::vector<uint8_t> ext_flag(nt, 0);
    std::vector<float> best_sc(nt, -1.0f);
    std::vector<uint32_t> touched;
    touched.reserve(16384);
    std::vector<uint32_t> neighbor_buf;
    neighbor_buf.reserve(512);
    uint32_t gen = 0;

    #pragma omp for schedule(dynamic, 1)
    for (int qi = 0; qi < nq; ++qi) {
      gen++;
      if (gen == 0) {
        std::fill(stamp.begin(), stamp.end(), 0u);
        gen = 1;
      }
      touched.clear();
      int64_t qs = qo[qi];
      int lq = static_cast<int>(qo[qi + 1] - qs);
      scan_index_for_query(
          *idx, q1 + qs, q2 + qs, lq, t1, t2, to, m1, m2s,
          tab_z1, tab_z2, abs_thr, rel_drop, max_nbr, max_bkt,
          min_hits, diag_band, query_stride, gen,
          stamp, d1_arr, d2_arr, last_ext_d, ext_flag, best_sc, touched, neighbor_buf,
          tot_lookups, tot_entries, tot_ext);

      tot_touched += touched.size();
      int take = std::min(top_k, static_cast<int>(touched.size()));
      if (take > 0) {
        auto cmp_local = [&](uint32_t a, uint32_t b) {
          return best_sc[a] != best_sc[b] ? best_sc[a] > best_sc[b] : a < b;
        };
        if (static_cast<int>(touched.size()) > take) {
          std::nth_element(touched.begin(), touched.begin() + take, touched.end(), cmp_local);
        }
        std::sort(touched.begin(), touched.begin() + take, cmp_local);
      }

      int32_t* row_id = out_cands + static_cast<int64_t>(qi) * top_k;
      float* row_sc = out_scores + static_cast<int64_t>(qi) * top_k;
      out_counts[qi] = take;
      for (int j = 0; j < take; ++j) {
        uint32_t sid = touched[j];
        row_id[j] = static_cast<int32_t>(sid);
        row_sc[j] = best_sc[sid];
      }
      for (int j = take; j < top_k; ++j) {
        row_id[j] = -1;
        row_sc[j] = -1.0f;
      }
    }
  }

  if (out_stats) {
    out_stats[0] = tot_lookups;
    out_stats[1] = tot_entries;
    out_stats[2] = tot_ext;
    out_stats[3] = tot_touched;
  }
}

extern "C" void score_cands_2ch_i16(
    const uint8_t* q1, const uint8_t* q2, const int64_t* qo, int nq,
    const uint8_t* t1, const uint8_t* t2, const int64_t* to,
    const int32_t* cand_ids, const int32_t* cand_counts, int max_k,
    const float* m1, const float* m2s, float go, float ge,
    float scale, float* out_scores, uint64_t* out_n_fallbacks) {
  score_cands_i16_driver<false>(
      q1, q2, nullptr, qo, nq, t1, t2, nullptr, to,
      cand_ids, cand_counts, max_k, m1, m2s, nullptr, go, ge, scale, out_scores, out_n_fallbacks);
}

extern "C" void score_cands_3ch_i16(
    const uint8_t* q1, const uint8_t* q2, const uint8_t* q3, const int64_t* qo, int nq,
    const uint8_t* t1, const uint8_t* t2, const uint8_t* t3, const int64_t* to,
    const int32_t* cand_ids, const int32_t* cand_counts, int max_k,
    const float* m1, const float* m2s, const float* m3, float go, float ge,
    float scale, float* out_scores, uint64_t* out_n_fallbacks) {
  score_cands_i16_driver<true>(
      q1, q2, q3, qo, nq, t1, t2, t3, to,
      cand_ids, cand_counts, max_k, m1, m2s, m3, go, ge, scale, out_scores, out_n_fallbacks);
}

extern "C" void global_dot_omp(
    const float* Q, int nq,
    const float* T, int nt,
    int dim,
    float* out_G) {
  constexpr int TB = 64;
  const int n_tiles = (nt + TB - 1) / TB;

#if BIFOCAL_AVX512
  constexpr int QB = 4;
  #pragma omp parallel for schedule(static)
  for (int tile = 0; tile < n_tiles; ++tile) {
    int t_start = tile * TB;
    int t_end = std::min(nt, t_start + TB);

    int qi = 0;
    for (; qi + QB <= nq; qi += QB) {
      const float* q0 = Q + static_cast<int64_t>(qi + 0) * dim;
      const float* q1 = Q + static_cast<int64_t>(qi + 1) * dim;
      const float* q2 = Q + static_cast<int64_t>(qi + 2) * dim;
      const float* q3 = Q + static_cast<int64_t>(qi + 3) * dim;
      float* g0 = out_G + static_cast<int64_t>(qi + 0) * nt;
      float* g1 = out_G + static_cast<int64_t>(qi + 1) * nt;
      float* g2 = out_G + static_cast<int64_t>(qi + 2) * nt;
      float* g3 = out_G + static_cast<int64_t>(qi + 3) * nt;

      int ti = t_start;
      for (; ti + 4 <= t_end; ti += 4) {
        const float* t0 = T + static_cast<int64_t>(ti + 0) * dim;
        const float* t1 = T + static_cast<int64_t>(ti + 1) * dim;
        const float* t2 = T + static_cast<int64_t>(ti + 2) * dim;
        const float* t3 = T + static_cast<int64_t>(ti + 3) * dim;

        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();

        int d = 0;
        for (; d + 16 <= dim; d += 16) {
          __m512 vq0 = _mm512_loadu_ps(q0 + d);
          __m512 vq1 = _mm512_loadu_ps(q1 + d);
          __m512 vq2 = _mm512_loadu_ps(q2 + d);
          __m512 vq3 = _mm512_loadu_ps(q3 + d);

          __m512 vt0 = _mm512_loadu_ps(t0 + d);
          a00 = _mm512_fmadd_ps(vq0, vt0, a00);
          a10 = _mm512_fmadd_ps(vq1, vt0, a10);
          a20 = _mm512_fmadd_ps(vq2, vt0, a20);
          a30 = _mm512_fmadd_ps(vq3, vt0, a30);

          __m512 vt1 = _mm512_loadu_ps(t1 + d);
          a01 = _mm512_fmadd_ps(vq0, vt1, a01);
          a11 = _mm512_fmadd_ps(vq1, vt1, a11);
          a21 = _mm512_fmadd_ps(vq2, vt1, a21);
          a31 = _mm512_fmadd_ps(vq3, vt1, a31);

          __m512 vt2 = _mm512_loadu_ps(t2 + d);
          a02 = _mm512_fmadd_ps(vq0, vt2, a02);
          a12 = _mm512_fmadd_ps(vq1, vt2, a12);
          a22 = _mm512_fmadd_ps(vq2, vt2, a22);
          a32 = _mm512_fmadd_ps(vq3, vt2, a32);

          __m512 vt3 = _mm512_loadu_ps(t3 + d);
          a03 = _mm512_fmadd_ps(vq0, vt3, a03);
          a13 = _mm512_fmadd_ps(vq1, vt3, a13);
          a23 = _mm512_fmadd_ps(vq2, vt3, a23);
          a33 = _mm512_fmadd_ps(vq3, vt3, a33);
        }

        float s00 = _mm512_reduce_add_ps(a00), s01 = _mm512_reduce_add_ps(a01), s02 = _mm512_reduce_add_ps(a02), s03 = _mm512_reduce_add_ps(a03);
        float s10 = _mm512_reduce_add_ps(a10), s11 = _mm512_reduce_add_ps(a11), s12 = _mm512_reduce_add_ps(a12), s13 = _mm512_reduce_add_ps(a13);
        float s20 = _mm512_reduce_add_ps(a20), s21 = _mm512_reduce_add_ps(a21), s22 = _mm512_reduce_add_ps(a22), s23 = _mm512_reduce_add_ps(a23);
        float s30 = _mm512_reduce_add_ps(a30), s31 = _mm512_reduce_add_ps(a31), s32 = _mm512_reduce_add_ps(a32), s33 = _mm512_reduce_add_ps(a33);

        for (; d < dim; ++d) {
          s00 += q0[d] * t0[d]; s01 += q0[d] * t1[d]; s02 += q0[d] * t2[d]; s03 += q0[d] * t3[d];
          s10 += q1[d] * t0[d]; s11 += q1[d] * t1[d]; s12 += q1[d] * t2[d]; s13 += q1[d] * t3[d];
          s20 += q2[d] * t0[d]; s21 += q2[d] * t1[d]; s22 += q2[d] * t2[d]; s23 += q2[d] * t3[d];
          s30 += q3[d] * t0[d]; s31 += q3[d] * t1[d]; s32 += q3[d] * t2[d]; s33 += q3[d] * t3[d];
        }
        g0[ti + 0] = s00; g0[ti + 1] = s01; g0[ti + 2] = s02; g0[ti + 3] = s03;
        g1[ti + 0] = s10; g1[ti + 1] = s11; g1[ti + 2] = s12; g1[ti + 3] = s13;
        g2[ti + 0] = s20; g2[ti + 1] = s21; g2[ti + 2] = s22; g2[ti + 3] = s23;
        g3[ti + 0] = s30; g3[ti + 1] = s31; g3[ti + 2] = s32; g3[ti + 3] = s33;
      }
      for (; ti < t_end; ++ti) {
        const float* t0 = T + static_cast<int64_t>(ti) * dim;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int d = 0;
        for (; d + 16 <= dim; d += 16) {
          __m512 vt = _mm512_loadu_ps(t0 + d);
          a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), vt, a0);
          a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d), vt, a1);
          a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + d), vt, a2);
          a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + d), vt, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; d < dim; ++d) {
          s0 += q0[d] * t0[d]; s1 += q1[d] * t0[d]; s2 += q2[d] * t0[d]; s3 += q3[d] * t0[d];
        }
        g0[ti] = s0; g1[ti] = s1; g2[ti] = s2; g3[ti] = s3;
      }
    }
    for (; qi < nq; ++qi) {
      const float* q0 = Q + static_cast<int64_t>(qi) * dim;
      float* g0 = out_G + static_cast<int64_t>(qi) * nt;
      for (int ti = t_start; ti < t_end; ++ti) {
        const float* t0 = T + static_cast<int64_t>(ti) * dim;
        __m512 a0 = _mm512_setzero_ps();
        int d = 0;
        for (; d + 16 <= dim; d += 16) {
          a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), _mm512_loadu_ps(t0 + d), a0);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        for (; d < dim; ++d) s0 += q0[d] * t0[d];
        g0[ti] = s0;
      }
    }
  }
#else
  #pragma omp parallel for schedule(static)
  for (int tile = 0; tile < n_tiles; ++tile) {
    int t_start = tile * TB;
    int t_end = std::min(nt, t_start + TB);
    for (int qi = 0; qi < nq; ++qi) {
      const float* q0 = Q + static_cast<int64_t>(qi) * dim;
      float* g0 = out_G + static_cast<int64_t>(qi) * nt;
      for (int ti = t_start; ti < t_end; ++ti) {
        const float* t0 = T + static_cast<int64_t>(ti) * dim;
        float s = 0.0f;
        for (int d = 0; d < dim; ++d) s += q0[d] * t0[d];
        g0[ti] = s;
      }
    }
  }
#endif
}

extern "C" void union_seed_and_global_topg_omp(
    const float* G, int nq, int nt,
    const int32_t* seed_cands, const int32_t* seed_cnts, int seed_max_k,
    int hybrid_g,
    int32_t* out_union_cands, int32_t* out_union_cnts, int out_max_k) {
  #pragma omp parallel
  {
    std::vector<uint32_t> stamp(nt, 0u);
    std::vector<int32_t> idx_buf;
    if (hybrid_g > 0) idx_buf.resize(nt);
    uint32_t gen = 0;

    #pragma omp for schedule(dynamic, 1)
    for (int qi = 0; qi < nq; ++qi) {
      gen++;
      if (gen == 0) {
        std::fill(stamp.begin(), stamp.end(), 0u);
        gen = 1;
      }
      int32_t* dst = out_union_cands + static_cast<int64_t>(qi) * out_max_k;
      int out_n = 0;

      if (seed_cands != nullptr && seed_cnts != nullptr && seed_max_k > 0) {
        const int32_t* srow = seed_cands + static_cast<int64_t>(qi) * seed_max_k;
        int sc = seed_cnts[qi];
        for (int j = 0; j < sc && out_n < out_max_k; ++j) {
          int32_t sid = srow[j];
          if (sid >= 0 && sid < nt && stamp[sid] != gen) {
            stamp[sid] = gen;
            dst[out_n++] = sid;
          }
        }
      }

      if (hybrid_g > 0) {
        const float* grow = G + static_cast<int64_t>(qi) * nt;
        int gtake = std::min(hybrid_g, nt);
        for (int t = 0; t < nt; ++t) idx_buf[t] = t;
        if (gtake < nt) {
          auto cmp_global = [&](int32_t a, int32_t b) {
            return grow[a] != grow[b] ? grow[a] > grow[b] : a < b;
          };
          std::nth_element(idx_buf.begin(), idx_buf.begin() + gtake, idx_buf.end(), cmp_global);
        }
        for (int j = 0; j < gtake && out_n < out_max_k; ++j) {
          int32_t sid = idx_buf[j];
          if (stamp[sid] != gen) {
            stamp[sid] = gen;
            dst[out_n++] = sid;
          }
        }
      }

      out_union_cnts[qi] = out_n;
      for (int j = out_n; j < out_max_k; ++j) dst[j] = -1;
    }
  }
}
