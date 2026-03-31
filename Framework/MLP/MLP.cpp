#include "MLP.h"
#include <cassert>

MLP::MLP(const std::vector<size_t>& layer_sizes,
         Activations::Type hidden_activation,
         Activations::Type output_activation,
         Loss::Type loss) :
    hidden_act_type(hidden_activation),
    output_act_type(output_activation),
    loss_type(loss)
{
    assert(layer_sizes.size() >= 2 && "MLP must have at least an input and an output layer!");

    // Create one DenseLayer per consecutive pair of sizes
    size_t len = layer_sizes.size() - 1;
    for (size_t i = 0; i < len; i++) {
        layers.push_back(DenseLayer(layer_sizes[i], layer_sizes[i + 1]));
    }
}

Matrix MLP::forward(const Matrix& X) {
    // Clear stale cache from previous forward pass
    Z_caches.clear();
    A_caches.clear();

    Matrix curr_A = X;
    A_caches.push_back(curr_A);  // A_caches[0] = raw input

    // --- Hidden Layers ---
    size_t len = layers.size() - 1;
    for (size_t i = 0; i < len; i++) {
        // Linear transformation: Z = W * A + B
        Matrix Z = layers[i].forward(curr_A);
        Z_caches.push_back(Z);

        // Non-linear activation
        switch (hidden_act_type) {
            case Activations::Type::ReLU:      curr_A = Activations::relu(Z);       break;
            case Activations::Type::Sigmoid:   curr_A = Activations::sigmoid(Z);    break;
            case Activations::Type::Tanh:      curr_A = Activations::tanh(Z);       break;
            case Activations::Type::LeakyReLU: curr_A = Activations::leaky_relu(Z); break;
            default:                           assert(false && "Unsupported hidden activation!");
        }
        A_caches.push_back(curr_A);  // A_caches[i+1] = post-activation of layer i
    }

    // --- Output Layer ---
    size_t last_idx = layers.size() - 1;
    Matrix Z_out = layers[last_idx].forward(curr_A);
    Z_caches.push_back(Z_out);

    switch (output_act_type) {
        case Activations::Type::Softmax: curr_A = Activations::softmax(Z_out); break;
        case Activations::Type::Sigmoid: curr_A = Activations::sigmoid(Z_out); break;
        case Activations::Type::None:    curr_A = Z_out;                        break;  // Linear output for regression
        default:                         assert(false && "Unsupported output activation!");
    }
    A_caches.push_back(curr_A);  // A_caches[last+1] = final network output

    return curr_A;
}

double MLP::train_step(const Matrix& X, const Matrix& Y, double learning_rate) {
    // --- Forward Pass ---
    forward(X);
    const Matrix& output = A_caches.back();
    size_t last = layers.size() - 1;

    // --- Compute Scalar Loss (for logging only, not used in backprop) ---
    double loss = 0.0;
    switch (loss_type) {
        case Loss::Type::CrossEntropy: loss = Loss::cross_entropy(output, Y); break;
        case Loss::Type::MSE:          loss = Loss::mse(output, Y);           break;
        default:                       assert(false && "Unsupported loss type!");
    }

    // --- Compute Output Layer Gradient dZ ---
    Matrix dZ;
    if (output_act_type == Activations::Type::Softmax &&
        loss_type       == Loss::Type::CrossEntropy) {
        // Softmax + Cross-Entropy gradients cancel into a single clean expression.
        // dZ = (output - Y) / batch_size
        dZ = Loss::softmax_cross_entropy_derivative(output, Y);
    } else {
        // General case: compute dA from loss, then multiply by activation derivative
        Matrix dA;
        switch (loss_type) {
            case Loss::Type::MSE:
                dA = Loss::mse_derivative(output, Y); break;
            case Loss::Type::CrossEntropy:
                // Cross-Entropy without Softmax requires a full Jacobian — not implemented
                assert(false && "Standalone CrossEntropy derivative without Softmax is not implemented!");
                break;
        }

        switch (output_act_type) {
            case Activations::Type::Sigmoid:
                // sigmoid_derivative takes post-activation value
                dZ = dA.hadamard(Activations::sigmoid_derivative(output)); break;
            case Activations::Type::None:
                // Linear output: activation derivative is 1 everywhere
                dZ = dA; break;
            default:
                assert(false && "Unsupported output activation for this loss combination!");
        }
    }

    // --- Backward Through Output Layer ---
    // layers[last].backward returns dA for the layer below
    Matrix dA_prev = layers[last].backward(dZ, learning_rate);

    // --- Backward Through Hidden Layers (reverse order) ---
    for (int i = static_cast<int>(last) - 1; i >= 0; i--) {
        Matrix dZ_current;

        switch (hidden_act_type) {
            // ReLU / LeakyReLU derivatives use pre-activation Z (stored in Z_caches)
            case Activations::Type::ReLU:
                dZ_current = dA_prev.hadamard(Activations::relu_derivative(Z_caches[i])); break;
            case Activations::Type::LeakyReLU:
                dZ_current = dA_prev.hadamard(Activations::leaky_relu_derivative(Z_caches[i])); break;
            // Sigmoid / Tanh derivatives use post-activation A (stored in A_caches)
            // A_caches[i+1] is the post-activation output of layer i
            case Activations::Type::Sigmoid:
                dZ_current = dA_prev.hadamard(Activations::sigmoid_derivative(A_caches[i + 1])); break;
            case Activations::Type::Tanh:
                dZ_current = dA_prev.hadamard(Activations::tanh_derivative(A_caches[i + 1])); break;
            default:
                assert(false && "Unsupported hidden activation!");
        }

        // Pass gradient further back to the previous layer
        dA_prev = layers[i].backward(dZ_current, learning_rate);
    }

    return loss;
}

std::vector<size_t> MLP::predict(const Matrix& X) {
    Matrix probabilities = forward(X);
    return probabilities.argmax();
}

double MLP::accuracy(const Matrix& X, const Matrix& Y) {
    std::vector<size_t> preds       = predict(X);
    std::vector<size_t> true_labels = Y.argmax();
    assert(preds.size() == true_labels.size() && "Accuracy: prediction and label count must match!");

    size_t correct = 0;
    size_t len = preds.size();
    for (size_t i = 0; i < len; i++) {
        if (preds[i] == true_labels[i]) correct++;
    }
    return static_cast<double>(correct) / static_cast<double>(len);
}