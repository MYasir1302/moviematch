// MovieMatch engine: Cholesky solve.
#include "mm/linalg.h"

#include <cmath>

namespace mm {

bool cholesky_solve(double* A, double* b, int k) {
    // Factor A = L L^T in place (lower triangle holds L).
    for (int j = 0; j < k; ++j) {
        double d = A[j * k + j];
        for (int p = 0; p < j; ++p) d -= A[j * k + p] * A[j * k + p];
        if (!(d > 0.0)) return false;
        d = std::sqrt(d);
        A[j * k + j] = d;
        for (int i = j + 1; i < k; ++i) {
            double s = A[i * k + j];
            for (int p = 0; p < j; ++p) s -= A[i * k + p] * A[j * k + p];
            A[i * k + j] = s / d;
        }
    }
    // Forward substitution: L y = b.
    for (int i = 0; i < k; ++i) {
        double s = b[i];
        for (int p = 0; p < i; ++p) s -= A[i * k + p] * b[p];
        b[i] = s / A[i * k + i];
    }
    // Back substitution: L^T x = y.
    for (int i = k - 1; i >= 0; --i) {
        double s = b[i];
        for (int p = i + 1; p < k; ++p) s -= A[p * k + i] * b[p];
        b[i] = s / A[i * k + i];
    }
    return true;
}

}  // namespace mm
