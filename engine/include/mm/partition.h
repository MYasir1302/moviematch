// MovieMatch engine: splitting users across MPI processes.
#pragma once

#include <cstdint>
#include <vector>

namespace mm {

// Boundaries b[0..parts] with b[0] = 0 and b[parts] = n_rows; part r owns rows
// [b[r], b[r+1]).
//
// By ratings: each part gets about the same number of ratings (nonzeros), so
// heavy users do not overload one process. ptr is the CSR row pointer.
std::vector<int32_t> partition_by_ratings(const std::vector<int64_t>& ptr, int parts);

// By users: each part gets the same number of rows, ignoring how many ratings
// they hold. Kept for the load-balance comparison in the report.
std::vector<int32_t> partition_by_users(int32_t n_rows, int parts);

}  // namespace mm
