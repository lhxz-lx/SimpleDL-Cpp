#ifndef MLP_H
#define MLP_H

#include <vector>
#include "Matrix.h"
#include "DenseLayer.h"
#include "Activations.h"
#include "Loss.h"

// A fully-connected Multi-Layer Perceptron.
// All hidden layers share the same activation function (hidden_act_type).
// The output layer uses a separate activation function (output_act_type).
//
// Forward pass data flow (N layers total):
//   A_caches[0]   = input X
//   Z_caches[i]   = layers[i].forward(A_caches[i])       <- pre-activation
//   A_caches[i+1] = activate(Z_caches[i])                <- post-activation
//
// A_caches has N+1 entries (includes raw input), Z_caches has N entries.
class MLP {
private:
    // --- Network Structure ---
    std::vector<DenseLayer> layers;

    // --- Forward Pass Caches ---
    std::vector<Matrix> A_caches;  // Post-activation outputs (+ raw input at index 0)
    std::vector<Matrix> Z_caches;  // Pre-activation outputs

    // --- Configuration ---
    Activations::Type hidden_act_type;  // Applied to all layers except the last
    Activations::Type output_act_type;  // Applied to the final layer
    Loss::Type loss_type;               // Loss function used in train_step

public:
    // Constructs the MLP and initializes all DenseLayer weights.
    // layer_sizes: {input_size, hidden1, hidden2, ..., output_size}
    // Example: MLP({784, 128, 10}, Type::ReLU, Type::Softmax, Loss::Type::CrossEntropy)
    MLP(const std::vector<size_t>& layer_sizes,
        Activations::Type hidden_activation = Activations::Type::ReLU,
        Activations::Type output_activation = Activations::Type::Softmax,
        Loss::Type        loss              = Loss::Type::CrossEntropy);

    // Forward pass: runs input through all layers and activations.
    // Populates A_caches and Z_caches for use in backward pass.
    // Input  shape: (input_size  x batch_size)
    // Output shape: (output_size x batch_size)
    Matrix forward(const Matrix& X);

    // Runs forward pass, computes loss, runs backward pass, updates parameters.
    // Returns scalar loss value for monitoring training progress.
    double train_step(const Matrix& X, const Matrix& Y, double learning_rate);

    // Returns predicted class index (argmax of output) for each sample in the batch.
    std::vector<size_t> predict(const Matrix& X);

    // Computes classification accuracy over a batch.
    // Y is one-hot encoded, shape: (num_classes x batch_size)
    double accuracy(const Matrix& X, const Matrix& Y);
};

#endif