// MovieMatch engine: alternating least squares (ALS) building blocks.
//
// Each step is written for a block of rows so the Phase 3 parallel engine can
// call the same functions on its own user block (MPI) and split the loops
// across threads (OpenMP). The serial engine simply passes the whole matrix.
#pragma once

#include <vector>

#include "mm/csr.h"
#include "mm/types.h"

namespace mm {

// Doubles stored per item in the movie-step buffer: packed lower triangle of
// G_i = sum p_u p_u^T, followed by b_i = sum r_ui p_u.
inline int item_stride(int k) { return k * (k + 1) / 2 + k; }

// Fill Q (n_items x k) with small seeded random values.
void init_item_factors(std::vector<double>& Q, int32_t n_items, int k, uint64_t seed);

// User step for rows [row_begin, row_end) of R:
// p_u = (Q_u^T Q_u + lambda * n_u * I)^-1 Q_u^T r_u.
// P points at the factor row of row_begin's user. Users with no ratings get zeros.
void solve_user_rows(const Csr& R, int32_t row_begin, int32_t row_end, const double* Q, double* P, int k,
                     double lambda);

// Movie step, local part: add each rating's contribution to its item's G_i and
// b_i in sums (n_items * item_stride(k) doubles). P points at row_begin's user.
void accumulate_item_sums(const Csr& R, int32_t row_begin, int32_t row_end, const double* P, int k,
                          double* sums);

// Movie step, local part, movie by movie: Rt is the transpose of R (rows are
// movies, columns are this block's users). For each movie in [item_begin,
// item_end) the sums are built in a small accumulator that stays in cache and
// written to sums once (overwriting), instead of adding every rating straight
// into the large buffer. sums holds the rows of these movies, starting with
// item_begin. P points at the factor row of the block's first user.
void accumulate_item_sums_by_movie(const Csr& Rt, int32_t item_begin, int32_t item_end, const double* P, int k,
                                   double* sums);

// Movie step, solve part for items [item_begin, item_end):
// q_i = (G_i + lambda * n_i * I)^-1 b_i. sums holds the rows of these items only,
// starting with item_begin (so a process can pass just its own block); Q is the
// full matrix. Items with no ratings keep their old factors.
void solve_items_from_sums(const double* sums, const std::vector<int32_t>& item_counts, int32_t item_begin,
                           int32_t item_end, double* Q, int k, double lambda);

// Sum of squared errors of clamped predictions over ratings; count returned too.
void squared_error(const std::vector<Rating>& ratings, const double* P, const double* Q, int k, double& sse,
                   int64_t& count);

// Prediction clamped to the MovieLens scale [0.5, 5].
double predict_clamped(const double* p, const double* q, int k);

// Full serial training. Fills stats with one entry per iteration.
Model train_als_serial(const Dataset& d, const std::vector<Rating>& train, const std::vector<Rating>& test,
                       const AlsOptions& opt, std::vector<IterStats>& stats, bool verbose);

}  // namespace mm
