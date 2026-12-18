// MovieMatch engine: compressed sparse row storage of the rating matrix.
#pragma once

#include <cstdint>
#include <vector>

#include "mm/types.h"

namespace mm {

// Rows are users (or items for a transposed matrix); only filled entries are stored.
struct Csr {
    int32_t n_rows = 0;
    int32_t n_cols = 0;
    std::vector<int64_t> ptr;  // size n_rows + 1; row r spans [ptr[r], ptr[r+1])
    std::vector<int32_t> col;  // column index of each stored entry
    std::vector<float> val;    // rating of each stored entry

    int64_t nnz() const { return static_cast<int64_t>(col.size()); }
    int64_t row_len(int32_t r) const { return ptr[r + 1] - ptr[r]; }
};

// Build a user x item CSR from a list of ratings (counting sort, O(n)).
Csr build_csr_by_user(const std::vector<Rating>& ratings, int32_t n_users, int32_t n_items);

// Transpose: the result's rows are R's columns (items), its columns R's rows (users).
Csr transpose(const Csr& R);

// Number of ratings per column (item), used for the weighted regularization.
std::vector<int32_t> column_counts(const Csr& m);

}  // namespace mm
