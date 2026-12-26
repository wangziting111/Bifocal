// Exact affine-gap Smith-Waterman traceback for Dual (2-channel) and Dual+AA (3-channel).
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

template <bool UseThird>
int sw_traceback_impl(
    const uint8_t* q1, const uint8_t* q2, const uint8_t* q3, int query_length,
    const uint8_t* t1, const uint8_t* t2, const uint8_t* t3, int target_length,
    const float* m1, const float* m2, const float* m3, int alphabet_size,
    float gap_open, float gap_extend,
    char* output_operations, int output_capacity,
    int* query_start, int* target_start, int* query_end, int* target_end,
    float* output_score) {
  const int rows = query_length + 1;
  const int columns = target_length + 1;
  const size_t cells = static_cast<size_t>(rows) * columns;
  const float neg = -std::numeric_limits<float>::infinity();
  std::vector<float> h(cells, 0.0f);
  std::vector<float> vertical(cells, neg);
  std::vector<float> horizontal(cells, neg);
  // H: 0 stop, 1 diagonal, 2 vertical, 3 horizontal.
  std::vector<uint8_t> h_trace(cells, 0);
  // Gap traces: 0 opened from H, 1 extended from the same gap state.
  std::vector<uint8_t> vertical_trace(cells, 0);
  std::vector<uint8_t> horizontal_trace(cells, 0);
  float best = 0.0f;
  int best_i = 0;
  int best_j = 0;

  for (int i = 1; i <= query_length; ++i) {
    const int l1 = q1[i - 1], l2 = q2[i - 1];
    const int l3 = UseThird ? q3[i - 1] : 0;
    if (l1 >= alphabet_size || l2 >= alphabet_size || (UseThird && l3 >= alphabet_size)) return -2;
    for (int j = 1; j <= target_length; ++j) {
      const int r1 = t1[j - 1], r2 = t2[j - 1];
      const int r3 = UseThird ? t3[j - 1] : 0;
      if (r1 >= alphabet_size || r2 >= alphabet_size || (UseThird && r3 >= alphabet_size)) return -2;
      const size_t index = static_cast<size_t>(i) * columns + j;
      const size_t up = static_cast<size_t>(i - 1) * columns + j;
      const size_t left_index = static_cast<size_t>(i) * columns + j - 1;
      const size_t diagonal_index = static_cast<size_t>(i - 1) * columns + j - 1;

      const float vertical_open = h[up] - gap_open;
      const float vertical_extend = vertical[up] - gap_extend;
      if (vertical_open >= vertical_extend) {
        vertical[index] = vertical_open;
        vertical_trace[index] = 0;
      } else {
        vertical[index] = vertical_extend;
        vertical_trace[index] = 1;
      }

      const float horizontal_open = h[left_index] - gap_open;
      const float horizontal_extend = horizontal[left_index] - gap_extend;
      if (horizontal_open >= horizontal_extend) {
        horizontal[index] = horizontal_open;
        horizontal_trace[index] = 0;
      } else {
        horizontal[index] = horizontal_extend;
        horizontal_trace[index] = 1;
      }

      float sub = m1[l1 * alphabet_size + r1] + m2[l2 * alphabet_size + r2];
      if constexpr (UseThird) {
        sub += m3[l3 * alphabet_size + r3];
      }
      const float diagonal = h[diagonal_index] + sub;
      uint8_t state = 0;
      float value = 0.0f;
      if (diagonal > value) {
        value = diagonal;
        state = 1;
      }
      if (vertical[index] > value) {
        value = vertical[index];
        state = 2;
      }
      if (horizontal[index] > value) {
        value = horizontal[index];
        state = 3;
      }
      h[index] = value;
      h_trace[index] = state;
      if (value > best) {
        best = value;
        best_i = i;
        best_j = j;
      }
    }
  }

  *query_end = best_i;
  *target_end = best_j;
  *output_score = best;
  std::vector<char> reverse_operations;
  int i = best_i;
  int j = best_j;
  uint8_t state = h_trace[static_cast<size_t>(i) * columns + j];
  while (state != 0) {
    const size_t index = static_cast<size_t>(i) * columns + j;
    if (state == 1) {
      reverse_operations.push_back(':');
      --i;
      --j;
      state = h_trace[static_cast<size_t>(i) * columns + j];
    } else if (state == 2) {
      reverse_operations.push_back('1');
      const bool extend = vertical_trace[index] != 0;
      --i;
      state = extend ? 2 : h_trace[static_cast<size_t>(i) * columns + j];
    } else {
      reverse_operations.push_back('2');
      const bool extend = horizontal_trace[index] != 0;
      --j;
      state = extend ? 3 : h_trace[static_cast<size_t>(i) * columns + j];
    }
  }
  *query_start = i;
  *target_start = j;
  if (reverse_operations.size() + 1 > static_cast<size_t>(output_capacity)) {
    return -1;
  }
  std::reverse(reverse_operations.begin(), reverse_operations.end());
  std::copy(reverse_operations.begin(), reverse_operations.end(), output_operations);
  output_operations[reverse_operations.size()] = '\0';
  return static_cast<int>(reverse_operations.size());
}

}  // namespace

extern "C" int sw_traceback_2ch(
    const uint8_t* q1, const uint8_t* q2, int query_length,
    const uint8_t* t1, const uint8_t* t2, int target_length,
    const float* m1, const float* m2, int alphabet_size,
    float gap_open, float gap_extend,
    char* output_operations, int output_capacity,
    int* query_start, int* target_start, int* query_end, int* target_end,
    float* output_score) {
  return sw_traceback_impl<false>(
      q1, q2, nullptr, query_length, t1, t2, nullptr, target_length,
      m1, m2, nullptr, alphabet_size, gap_open, gap_extend,
      output_operations, output_capacity, query_start, target_start, query_end, target_end, output_score);
}

extern "C" int sw_traceback_3ch(
    const uint8_t* q1, const uint8_t* q2, const uint8_t* q3, int query_length,
    const uint8_t* t1, const uint8_t* t2, const uint8_t* t3, int target_length,
    const float* m1, const float* m2, const float* m3, int alphabet_size,
    float gap_open, float gap_extend,
    char* output_operations, int output_capacity,
    int* query_start, int* target_start, int* query_end, int* target_end,
    float* output_score) {
  return sw_traceback_impl<true>(
      q1, q2, q3, query_length, t1, t2, t3, target_length,
      m1, m2, m3, alphabet_size, gap_open, gap_extend,
      output_operations, output_capacity, query_start, target_start, query_end, target_end, output_score);
}
