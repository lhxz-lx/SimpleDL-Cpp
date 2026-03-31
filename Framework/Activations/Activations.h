#ifndef ACTIVATIONS_H
#define ACTIVATIONS_H

#include "Matrix.h"

// Note: This namespace defines a function named 'tanh', which shadows std::tanh.
// Avoid using 'using namespace Activations' alongside 'using namespace std' to
// prevent ambiguity. Always prefer explicit qualification: Activations::tanh().
namespace Activations {
    enum class Type {
        Sigmoid,
        ReLU,
        LeakyReLU,
        Tanh,
        Softmax,
        None
    };
    // --- Sigmoid ---

    // Sigmoid: σ(z) = 1 / (1 + e^(-z))
    // Input:  pre-activation matrix z
    // Output: element-wise activation, values in (0, 1)
    Matrix sigmoid(const Matrix& z);

    // Sigmoid derivative (uses post-activation value for efficiency):
    // σ'(z) = a * (1 - a), where a = σ(z)
    // Input:  post-activation matrix a (output of sigmoid forward pass)
    // Output: element-wise derivative
    Matrix sigmoid_derivative(const Matrix& a);

    // --- ReLU ---

    // ReLU: f(z) = max(0, z)
    // Input:  pre-activation matrix z
    // Output: element-wise activation, values in [0, +inf)
    Matrix relu(const Matrix& z);

    // ReLU derivative (uses pre-activation value):
    // f'(z) = 1 if z > 0, else 0
    // At z == 0, the subgradient is defined as 0 by convention.
    // Input:  pre-activation matrix z (NOT the output of relu forward pass)
    Matrix relu_derivative(const Matrix& z);

    // --- Leaky ReLU ---

    // Leaky ReLU: f(z) = z if z > 0, else alpha * z
    // Prevents dying neurons by allowing a small gradient for negative inputs.
    // Input:  pre-activation matrix z, leak coefficient alpha (default: 0.01)
    Matrix leaky_relu(const Matrix& z, double alpha = 0.01);

    // Leaky ReLU derivative:
    // f'(z) = 1 if z > 0, else alpha
    // Input:  pre-activation matrix z, same alpha used in the forward pass
    Matrix leaky_relu_derivative(const Matrix& z, double alpha = 0.01);

    // --- Tanh ---

    // Tanh: f(z) = tanh(z), output in (-1, 1)
    // Zero-centered, often preferred over sigmoid for hidden layers.
    // Input:  pre-activation matrix z
    Matrix tanh(const Matrix& z);

    // Tanh derivative (uses post-activation value for efficiency):
    // f'(z) = 1 - a^2, where a = tanh(z)
    // Input:  post-activation matrix a (output of tanh forward pass)
    Matrix tanh_derivative(const Matrix& a);

    // --- Softmax ---

    // Softmax: applied column-wise, treating each column as one sample in a batch.
    // softmax(z)_i = exp(z_i - max(z)) / sum(exp(z_j - max(z)))
    // The max subtraction is a standard numerical stability trick.
    // Input:  pre-activation matrix z, shape (num_classes x batch_size)
    // Output: probability distribution per column, each column sums to 1.
    Matrix softmax(const Matrix& z);

    // Note: softmax_derivative is intentionally omitted as a standalone function.
    // When paired with cross-entropy loss, the combined gradient simplifies to:
    //   dL/dz = output - one_hot_labels
    // which is computed directly in the loss/backprop layer, not here.

} // namespace Activations

#endif