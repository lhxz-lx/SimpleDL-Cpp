#ifndef DENSELAYER_H
#define DENSELAYER_H

#include "Matrix.h"

class DenseLayer {
private:
    // --- Learnable Parameters (可学习的参数) ---
    // W shape: [output_size, input_size]
    Matrix W; 
    
    // B shape: [output_size, 1]
    Matrix B; 

    // --- Forward Cache (前向传播缓存) ---
    // Stores the input matrix X during the forward pass.
    // X shape: [input_size, batch_size]
    // Crucial for calculating dW during the backward pass!
    Matrix X_cache; 

public:
    // Constructor: Initializes weights with random values and biases with zeros.
    DenseLayer(size_t input_size, size_t output_size);

    // Forward Pass: Computes Z = W * X + B
    // Input X shape: [input_size, batch_size]
    // Returns Z shape: [output_size, batch_size]
    Matrix forward(const Matrix& X);

    // Backward Pass: Computes gradients, updates weights, and passes error backward.
    // Input dZ shape: [output_size, batch_size] (Gradient from the next layer / activation)
    // Returns dX shape: [input_size, batch_size] (Gradient to pass to the previous layer)
    Matrix backward(const Matrix& dZ, double learning_rate);

    // --- Getters (Optional: for debugging and model saving) ---
    const Matrix& get_W() const {return W;}
    const Matrix& get_B() const {return B;}
};

#endif