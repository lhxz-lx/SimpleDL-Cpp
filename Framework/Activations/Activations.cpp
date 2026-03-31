#include "Activations.h"
#include <cmath>

namespace Activations {

    // --- Sigmoid ---

    Matrix sigmoid(const Matrix& z) {
        return z.map([](double x) {
            return 1.0 / (1.0 + std::exp(-x));
        });
    }

    Matrix sigmoid_derivative(const Matrix& a) {
        // a is the post-activation output: σ'= a(1 - a)
        return a.map([](double x) {
            return x * (1.0 - x);
        });
    }

    // --- ReLU ---

    Matrix relu(const Matrix& z) {
        return z.map([](double x) {
            return x > 0.0 ? x : 0.0;
        });
    }

    Matrix relu_derivative(const Matrix& z) {
        // z is the pre-activation input, subgradient at 0 is defined as 0
        return z.map([](double x) {
            return x > 0.0 ? 1.0 : 0.0;
        });
    }

    // --- Leaky ReLU ---

    Matrix leaky_relu(const Matrix& z, double alpha) {
        return z.map([alpha](double x) {
            return x > 0.0 ? x : alpha * x;
        });
    }

    Matrix leaky_relu_derivative(const Matrix& z, double alpha) {
        return z.map([alpha](double x) {
            return x > 0.0 ? 1.0 : alpha;
        });
    }

    // --- Tanh ---

    Matrix tanh(const Matrix& z) {
        return z.map([](double x) {
            return std::tanh(x);
        });
    }

    Matrix tanh_derivative(const Matrix& a) {
        // a is the post-activation output: tanh' = 1 - a^2
        return a.map([](double x) {
            return 1.0 - x * x;
        });
    }

    // --- Softmax ---

    Matrix softmax(const Matrix& z) {
        size_t rows = z.rows();
        size_t cols = z.cols();
        Matrix res(rows, cols);

        // Process each sample (column) independently
        for (size_t j = 0; j < cols; j++) {

            // Step 1: Find column max for numerical stability
            double max_val = z(0, j);
            for (size_t i = 1; i < rows; i++) {
                if (z(i, j) > max_val) max_val = z(i, j);
            }

            // Step 2: Compute shifted exponentials and accumulate sum
            double sum_exp = 0.0;
            for (size_t i = 0; i < rows; i++) {
                res(i, j) = std::exp(z(i, j) - max_val);
                sum_exp += res(i, j);
            }

            // Step 3: Normalize to get a valid probability distribution
            for (size_t i = 0; i < rows; i++) {
                res(i, j) /= sum_exp;
            }
        }
        return res;
    }

} // namespace Activations