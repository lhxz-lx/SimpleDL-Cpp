#include "DenseLayer.h"

DenseLayer::DenseLayer(size_t input_size, size_t output_size) :
    W(output_size, input_size), 
    B(output_size, 1, 0.0) {
    // Initialize weights with mean 0.0 and standard deviation 0.1 (Normal Distribution)
    W.randomize(0.0, 0.1);
}

Matrix DenseLayer::forward(const Matrix& X) {
    // 1. Cache the input for backpropagation: dW = dZ * X^T
    X_cache = X;
    
    // 2. Linear transformation: Z = W * X + B
    return (W * X).add_bias(B);
}

Matrix DenseLayer::backward(const Matrix& dZ, double learning_rate) {
    assert(!X_cache.empty() && "DenseLayer::backward: forward must be called before backward!");
    // --- Step 1: Calculate Gradients ---
    
    // dW = dZ * X^T
    // Shape: [output_size, batch] * [batch, input_size] -> [output_size, input_size]
    Matrix X_T = X_cache.transpose();
    Matrix dW = dZ * X_T;
    
    // dB = sum of dZ across the batch dimension
    // Shape: [output_size, 1]
    Matrix dB = dZ.sum_along_cols();
    
    // dX = W^T * dZ (Must be calculated BEFORE updating W!)
    // Shape: [input_size, output_size] * [output_size, batch] -> [input_size, batch]
    Matrix W_T = W.transpose();
    Matrix dX = W_T * dZ;

    // --- Step 2: Update Parameters (Gradient Descent) ---
    
    // W = W - learning_rate * dW (In-place update for max performance)
    dW *= learning_rate;
    W -= dW;
    
    // B = B - learning_rate * dB
    dB *= learning_rate;
    B -= dB;

    // --- Step 3: Return gradient for the previous layer ---
    return dX;
}