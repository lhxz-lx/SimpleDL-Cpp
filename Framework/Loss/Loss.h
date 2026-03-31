#ifndef LOSS_H
#define LOSS_H

#include "Matrix.h"

namespace Loss {
    enum class Type {
        MSE,
        CrossEntropy
    };
    // --- Mean Squared Error (MSE) ---
    // Best for regression tasks.
    // Computes the mean of the squared differences between output and target.
    double mse(const Matrix& output, const Matrix& target);

    // MSE Derivative
    // Computes the gradient of MSE with respect to the output.
    Matrix mse_derivative(const Matrix& output, const Matrix& target);

    // --- Cross-Entropy Loss ---
    // Best for multi-class classification tasks (usually follows a Softmax layer).
    // Computes the average cross-entropy loss across a batch of samples.
    double cross_entropy(const Matrix& output, const Matrix& target);

    // Combined Softmax + Cross-Entropy Derivative
    // This is a mathematically simplified, highly efficient gradient calculation.
    // It assumes the 'output' matrix is ALREADY the result of a Softmax function.
    // Formula: (Prediction - Target) / BatchSize
    Matrix softmax_cross_entropy_derivative(const Matrix& output, const Matrix& target);

} // namespace Loss

#endif