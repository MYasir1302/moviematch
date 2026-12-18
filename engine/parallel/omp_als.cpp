// MovieMatch engine: OpenMP versions of the ALS steps.
#include "omp_als.h"

#include <algorithm>
#include <omp.h>

#include "mm/als.h"

namespace mm {
namespace {
// Rows or items handled per scheduling step; small enough to balance uneven
// rows, large enough that the per-chunk scratch allocation does not matter.
constexpr int32_t kChunk = 64;
}  // namespace

void omp_user_step(const Csr& R, const double* Q, double* P, int k, double lambda) {
    const int32_t n = R.n_rows;
    const int32_t chunks = (n + kChunk - 1) / kChunk;
#pragma omp parallel for schedule(dynamic, 1)
    for (int32_t c = 0; c < chunks; ++c) {
        int32_t begin = c * kChunk;
        int32_t end = std::min(n, begin + kChunk);
        solve_user_rows(R, begin, end, Q, P + static_cast<size_t>(begin) * k, k, lambda);
    }
}

void omp_accumulate_by_movie(const Csr& Rt, const double* P, int k, double* sums) {
    const int32_t n = Rt.n_rows;
    const int32_t chunks = (n + kChunk - 1) / kChunk;
    const size_t stride = static_cast<size_t>(item_stride(k));
    // Popular movies have far more ratings than the rest, so chunks are handed out dynamically.
#pragma omp parallel for schedule(dynamic, 1)
    for (int32_t c = 0; c < chunks; ++c) {
        int32_t begin = c * kChunk;
        int32_t end = std::min(n, begin + kChunk);
        accumulate_item_sums_by_movie(Rt, begin, end, P, k, sums + static_cast<size_t>(begin) * stride);
    }
}

void omp_solve_items(const double* sums, const std::vector<int32_t>& item_counts, int32_t item_begin,
                     int32_t item_end, double* Q, int k, double lambda) {
    const int32_t n = item_end - item_begin;
    const int32_t chunks = (n + kChunk - 1) / kChunk;
    const size_t stride = static_cast<size_t>(item_stride(k));
#pragma omp parallel for schedule(dynamic, 1)
    for (int32_t c = 0; c < chunks; ++c) {
        int32_t begin = item_begin + c * kChunk;
        int32_t end = std::min(item_end, begin + kChunk);
        solve_items_from_sums(sums + static_cast<size_t>(begin - item_begin) * stride, item_counts, begin, end, Q, k,
                              lambda);
    }
}

void omp_csr_squared_error(const Csr& R, const double* P, const double* Q, int k, double& sse, double& count) {
    double s = 0, c = 0;
    const int32_t rows = R.n_rows;
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : s, c)
    for (int32_t u = 0; u < rows; ++u) {
        const double* p = P + static_cast<size_t>(u) * k;
        for (int64_t e = R.ptr[u]; e < R.ptr[u + 1]; ++e) {
            double err = R.val[e] - predict_clamped(p, Q + static_cast<size_t>(R.col[e]) * k, k);
            s += err * err;
            c += 1;
        }
    }
    sse = s;
    count = c;
}

}  // namespace mm
