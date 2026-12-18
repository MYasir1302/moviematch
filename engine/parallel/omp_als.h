// MovieMatch engine: OpenMP versions of the ALS steps (Phase 3).
//
// Each function splits the work of one MPI process across its threads and
// calls the block functions of mmcore, so the maths is the same as the
// serial prototype.
#pragma once

#include <vector>

#include "mm/csr.h"

namespace mm {

// User step over all rows of R (the process's own user block), rows split
// across threads in chunks with dynamic scheduling, because users have very
// different numbers of ratings.
void omp_user_step(const Csr& R, const double* Q, double* P, int k, double lambda);

// Movie sums for all movies from this process's users, movie by movie: Rt is
// the transpose of the process's user block. Threads take chunks of movies;
// each movie's sums are built by one thread in a cache-sized accumulator and
// written once, so threads never write to the same place and need no locks.
// sums gets n_items * item_stride(k) doubles, ready for the MPI reduction.
void omp_accumulate_by_movie(const Csr& Rt, const double* P, int k, double* sums);

// Movie solve for items [item_begin, item_end), split across threads. sums holds
// the rows of these items, starting with item_begin.
void omp_solve_items(const double* sums, const std::vector<int32_t>& item_counts, int32_t item_begin,
                     int32_t item_end, double* Q, int k, double lambda);

// Sum of squared errors of clamped predictions over the entries of R, where
// row r of R belongs to the user whose factors start at P + r * k.
void omp_csr_squared_error(const Csr& R, const double* P, const double* Q, int k, double& sse, double& count);

}  // namespace mm
