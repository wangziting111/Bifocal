// Exhaustive FP32 affine-gap Smith-Waterman kernels for Dual (2-channel) and Dual+AA (3-channel).
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
constexpr int ALPHA = 32;
}  // namespace

extern "C" void set_num_threads(int threads) {
#ifdef _OPENMP
  omp_set_num_threads(threads);
#else
  (void)threads;
#endif
}

extern "C" float score_pair_2ch_ref(
    const uint8_t* q1, const uint8_t* q2, int lq,
    const uint8_t* t1, const uint8_t* t2, int lt,
    const float* m1, const float* m2, float go, float ge) {
  const float neg = -std::numeric_limits<float>::infinity();
  std::vector<float> h(lt + 1, 0.0f), v(lt + 1, neg);
  float best = 0.0f;
  for (int i = 0; i < lq; ++i) {
    float left = 0.0f, diag = 0.0f, horiz = neg;
    const float* r1 = m1 + q1[i] * ALPHA;
    const float* r2 = m2 + q2[i] * ALPHA;
    for (int j = 0; j < lt; ++j) {
      float up = h[j + 1];
      v[j + 1] = std::max(up - go, v[j + 1] - ge);
      horiz = std::max(left - go, horiz - ge);
      float sub = r1[t1[j]] + r2[t2[j]];
      left = std::max(0.0f, std::max(diag + sub, std::max(horiz, v[j + 1])));
      h[j + 1] = left;
      best = std::max(best, left);
      diag = up;
    }
  }
  return best;
}

extern "C" float score_pair_3ch_ref(
    const uint8_t* q1, const uint8_t* q2, const uint8_t* q3, int lq,
    const uint8_t* t1, const uint8_t* t2, const uint8_t* t3, int lt,
    const float* m1, const float* m2, const float* m3, float go, float ge) {
  const float neg = -std::numeric_limits<float>::infinity();
  std::vector<float> h(lt + 1, 0.0f), v(lt + 1, neg);
  float best = 0.0f;
  for (int i = 0; i < lq; ++i) {
    float left = 0.0f, diag = 0.0f, horiz = neg;
    const float* r1 = m1 + q1[i] * ALPHA;
    const float* r2 = m2 + q2[i] * ALPHA;
    const float* r3 = m3 + q3[i] * ALPHA;
    for (int j = 0; j < lt; ++j) {
      float up = h[j + 1];
      v[j + 1] = std::max(up - go, v[j + 1] - ge);
      horiz = std::max(left - go, horiz - ge);
      float sub = r1[t1[j]] + r2[t2[j]] + r3[t3[j]];
      left = std::max(0.0f, std::max(diag + sub, std::max(horiz, v[j + 1])));
      h[j + 1] = left;
      best = std::max(best, left);
      diag = up;
    }
  }
  return best;
}

extern "C" void score_db_2ch(
    const uint8_t* q1, const uint8_t* q2, const int64_t* qo, int nq,
    const uint8_t* t1, const uint8_t* t2, const int64_t* to, int nt,
    const float* m1, const float* m2, float go, float ge, float* out) {
#if defined(__AVX512F__)
  constexpr int lanes = 16;
  const float neg = -std::numeric_limits<float>::infinity();
  #pragma omp parallel for schedule(dynamic)
  for (int base = 0; base < nt; base += lanes) {
    const __m512 zero = _mm512_setzero_ps(), open = _mm512_set1_ps(go),
                 ext = _mm512_set1_ps(ge), lowest = _mm512_set1_ps(neg);
    int n = std::min(lanes, nt - base), len = 0;
    for (int k = 0; k < n; ++k) len = std::max(len, static_cast<int>(to[base + k + 1] - to[base + k]));
    std::vector<float> prof1(static_cast<size_t>(ALPHA) * len * lanes);
    std::vector<float> prof2(static_cast<size_t>(ALPHA) * len * lanes);
    for (int a = 0; a < ALPHA; ++a) {
      for (int j = 0; j < len; ++j) {
        for (int k = 0; k < lanes; ++k) {
          bool valid = k < n && j < (to[base + k + 1] - to[base + k]);
          size_t idx = (static_cast<size_t>(a) * len + j) * lanes + k;
          prof1[idx] = valid ? m1[a * ALPHA + t1[to[base + k] + j]] : neg;
          prof2[idx] = valid ? m2[a * ALPHA + t2[to[base + k] + j]] : neg;
        }
      }
    }
    std::vector<float> h(static_cast<size_t>(len) * lanes), v(static_cast<size_t>(len) * lanes);
    for (int i = 0; i < nq; ++i) {
      std::fill(h.begin(), h.end(), 0.0f);
      std::fill(v.begin(), v.end(), neg);
      __m512 best = zero;
      for (int64_t p = qo[i]; p < qo[i + 1]; ++p) {
        __m512 left = zero, diag = zero, horiz = lowest;
        const float* s1 = prof1.data() + static_cast<size_t>(q1[p]) * len * lanes;
        const float* s2 = prof2.data() + static_cast<size_t>(q2[p]) * len * lanes;
        for (int j = 0; j < len; ++j) {
          size_t off = static_cast<size_t>(j) * lanes;
          __m512 up = _mm512_loadu_ps(h.data() + off);
          __m512 vert = _mm512_max_ps(_mm512_sub_ps(up, open), _mm512_sub_ps(_mm512_loadu_ps(v.data() + off), ext));
          horiz = _mm512_max_ps(_mm512_sub_ps(left, open), _mm512_sub_ps(horiz, ext));
          __m512 sub = _mm512_add_ps(_mm512_loadu_ps(s1 + off), _mm512_loadu_ps(s2 + off));
          left = _mm512_max_ps(zero, _mm512_max_ps(_mm512_add_ps(diag, sub), _mm512_max_ps(horiz, vert)));
          _mm512_storeu_ps(h.data() + off, left);
          _mm512_storeu_ps(v.data() + off, vert);
          best = _mm512_max_ps(best, left);
          diag = up;
        }
      }
      _mm512_mask_storeu_ps(out + static_cast<int64_t>(i) * nt + base, (1u << n) - 1, best);
    }
  }
#else
  #pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < nq; ++i) {
    const int lq = static_cast<int>(qo[i + 1] - qo[i]);
    for (int j = 0; j < nt; ++j) {
      const int lt = static_cast<int>(to[j + 1] - to[j]);
      out[static_cast<int64_t>(i) * nt + j] = score_pair_2ch_ref(
          q1 + qo[i], q2 + qo[i], lq, t1 + to[j], t2 + to[j], lt, m1, m2, go, ge);
    }
  }
#endif
}

extern "C" void score_db_3ch(
    const uint8_t* q1, const uint8_t* q2, const uint8_t* q3, const int64_t* qo, int nq,
    const uint8_t* t1, const uint8_t* t2, const uint8_t* t3, const int64_t* to, int nt,
    const float* m1, const float* m2, const float* m3, float go, float ge, float* out) {
#if defined(__AVX512F__)
  constexpr int lanes = 16;
  const float neg = -std::numeric_limits<float>::infinity();
  #pragma omp parallel for schedule(dynamic)
  for (int base = 0; base < nt; base += lanes) {
    const __m512 zero = _mm512_setzero_ps(), open = _mm512_set1_ps(go),
                 ext = _mm512_set1_ps(ge), lowest = _mm512_set1_ps(neg);
    int n = std::min(lanes, nt - base), len = 0;
    for (int k = 0; k < n; ++k) len = std::max(len, static_cast<int>(to[base + k + 1] - to[base + k]));
    std::vector<float> prof1(static_cast<size_t>(ALPHA) * len * lanes);
    std::vector<float> prof2(static_cast<size_t>(ALPHA) * len * lanes);
    std::vector<float> prof3(static_cast<size_t>(ALPHA) * len * lanes);
    for (int a = 0; a < ALPHA; ++a) {
      for (int j = 0; j < len; ++j) {
        for (int k = 0; k < lanes; ++k) {
          bool valid = k < n && j < (to[base + k + 1] - to[base + k]);
          size_t idx = (static_cast<size_t>(a) * len + j) * lanes + k;
          prof1[idx] = valid ? m1[a * ALPHA + t1[to[base + k] + j]] : neg;
          prof2[idx] = valid ? m2[a * ALPHA + t2[to[base + k] + j]] : neg;
          prof3[idx] = valid ? m3[a * ALPHA + t3[to[base + k] + j]] : neg;
        }
      }
    }
    std::vector<float> h(static_cast<size_t>(len) * lanes), v(static_cast<size_t>(len) * lanes);
    for (int i = 0; i < nq; ++i) {
      std::fill(h.begin(), h.end(), 0.0f);
      std::fill(v.begin(), v.end(), neg);
      __m512 best = zero;
      for (int64_t p = qo[i]; p < qo[i + 1]; ++p) {
        __m512 left = zero, diag = zero, horiz = lowest;
        const float* s1 = prof1.data() + static_cast<size_t>(q1[p]) * len * lanes;
        const float* s2 = prof2.data() + static_cast<size_t>(q2[p]) * len * lanes;
        const float* s3 = prof3.data() + static_cast<size_t>(q3[p]) * len * lanes;
        for (int j = 0; j < len; ++j) {
          size_t off = static_cast<size_t>(j) * lanes;
          __m512 up = _mm512_loadu_ps(h.data() + off);
          __m512 vert = _mm512_max_ps(_mm512_sub_ps(up, open), _mm512_sub_ps(_mm512_loadu_ps(v.data() + off), ext));
          horiz = _mm512_max_ps(_mm512_sub_ps(left, open), _mm512_sub_ps(horiz, ext));
          __m512 dual = _mm512_add_ps(_mm512_loadu_ps(s1 + off), _mm512_loadu_ps(s2 + off));
          __m512 sub = _mm512_add_ps(dual, _mm512_loadu_ps(s3 + off));
          left = _mm512_max_ps(zero, _mm512_max_ps(_mm512_add_ps(diag, sub), _mm512_max_ps(horiz, vert)));
          _mm512_storeu_ps(h.data() + off, left);
          _mm512_storeu_ps(v.data() + off, vert);
          best = _mm512_max_ps(best, left);
          diag = up;
        }
      }
      _mm512_mask_storeu_ps(out + static_cast<int64_t>(i) * nt + base, (1u << n) - 1, best);
    }
  }
#else
  #pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < nq; ++i) {
    const int lq = static_cast<int>(qo[i + 1] - qo[i]);
    for (int j = 0; j < nt; ++j) {
      const int lt = static_cast<int>(to[j + 1] - to[j]);
      out[static_cast<int64_t>(i) * nt + j] = score_pair_3ch_ref(
          q1 + qo[i], q2 + qo[i], q3 + qo[i], lq,
          t1 + to[j], t2 + to[j], t3 + to[j], lt, m1, m2, m3, go, ge);
    }
  }
#endif
}
