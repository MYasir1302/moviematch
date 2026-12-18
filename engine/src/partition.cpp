// MovieMatch engine: user partitioning for MPI.
#include "mm/partition.h"

#include <stdexcept>

namespace mm {

std::vector<int32_t> partition_by_ratings(const std::vector<int64_t>& ptr, int parts) {
    if (parts < 1) throw std::runtime_error("number of parts must be at least 1");
    const int32_t n = static_cast<int32_t>(ptr.size()) - 1;
    const int64_t nnz = ptr.back();
    std::vector<int32_t> b(static_cast<size_t>(parts) + 1, 0);
    b[parts] = n;
    int32_t row = 0;
    for (int r = 1; r < parts; ++r) {
        // Move the cut until this part holds its share of all ratings.
        int64_t target = nnz * r / parts;
        while (row < n && ptr[row] < target) ++row;
        // The cut before or after the crossing row: take whichever lands closer.
        if (row > 0 && row > b[r - 1] && target - ptr[row - 1] < ptr[row] - target) --row;
        // Keep at least one row for each remaining part when possible.
        int32_t min_row = b[r - 1] + (n >= parts ? 1 : 0);
        int32_t max_row = n - (n >= parts ? (parts - r) : 0);
        if (row < min_row) row = min_row;
        if (row > max_row) row = max_row;
        b[r] = row;
    }
    return b;
}

std::vector<int32_t> partition_by_users(int32_t n_rows, int parts) {
    if (parts < 1) throw std::runtime_error("number of parts must be at least 1");
    std::vector<int32_t> b(static_cast<size_t>(parts) + 1, 0);
    for (int r = 0; r <= parts; ++r)
        b[r] = static_cast<int32_t>(static_cast<int64_t>(n_rows) * r / parts);
    return b;
}

}  // namespace mm
