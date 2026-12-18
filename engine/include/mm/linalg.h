// MovieMatch engine: small dense linear algebra for the k x k ALS systems.
#pragma once

namespace mm {

// Number of entries in the packed lower triangle of a k x k matrix.
inline int packed_size(int k) { return k * (k + 1) / 2; }

// Index of entry (a, c) with c <= a in the packed lower triangle.
inline int packed_index(int a, int c) { return a * (a + 1) / 2 + c; }

// Solve A x = b for a symmetric positive definite k x k matrix A.
// A is row-major and only its lower triangle is read; A is overwritten by
// its Cholesky factor and b by the solution. Returns false if A is not
// positive definite.
bool cholesky_solve(double* A, double* b, int k);

// Dot product of two length-k vectors.
inline double dot(const double* x, const double* y, int k) {
    double s = 0;
    for (int f = 0; f < k; ++f) s += x[f] * y[f];
    return s;
}

}  // namespace mm
