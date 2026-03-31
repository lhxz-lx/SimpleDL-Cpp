# SimpleDL-Cpp

A zero-dependency, lightweight Deep Learning framework implemented in C++ from the ground up. This project spans the entire stack of neural network computation: from an optimized **Matrix Engine** to a modular **MLP (Multi-Layer Perceptron)** architecture.

## 🚀 Key Features

### 1. Core Computational Engine (`Core_math`)
* **Cache-Friendly Matrix Ops:** Implements the **i-k-j loop order** for matrix multiplication, minimizing CPU cache misses.
* **Flattened 1D Storage:** High-performance row-major memory layout using `std::vector<double>`.
* **Template Map Interface:** Zero-overhead functional mapping for element-wise operations (ReLU, Sigmoid, etc.) using C++ templates and compiler inlining.

### 2. Modular Framework Design (`Framework`)
* **Decoupled Architecture:** Inspired by PyTorch, separating **Layers**, **Activations**, and **Loss Functions** to ensure maximum flexibility and clean code.
* **DenseLayer with State Caching:** Automatically caches input states ($X$) during the forward pass to enable efficient backpropagation.
* **Joint Gradient Optimization:** Includes a mathematically optimized **Softmax + Cross-Entropy** combined derivative to prevent numerical instability and redundant computation.

### 3. Advanced MLP Capabilities
* **Dynamic Topology:** Easily construct networks with an arbitrary number of layers and neurons (e.g., `{784, 128, 64, 10}`).
* **In-Place Parameter Updates:** Leverages compound assignment operators (`+=`, `-=`, `*=`) for **Zero-Copy** weight updates during Gradient Descent.
* **Comprehensive Evaluation:** Built-in `predict` and `accuracy` methods powered by a low-level `argmax` engine.

## 🛠️ Project Structure

```text
.
├── Core_math/          # Low-level linear algebra engine
│   └── Matrix.h/cpp    # Optimized matrix operations
└── Framework/          # High-level Neural Network components
    ├── Layers/         # Dense (Linear) layers with backprop logic
    ├── Activations/    # ReLU, Sigmoid, Tanh, Softmax, etc.
    ├── Loss/           # MSE and Cross-Entropy loss functions
    └── MLP.h/cpp       # The "Master Controller" for training and inference
```

## 💻 Usage Example: Solving XOR

```cpp
#include "MLP.h"

int main() {
    // Define a 2-4-2 network: 2 inputs, 4 hidden neurons, 2 outputs
    // Hidden: ReLU | Output: Softmax | Loss: Cross-Entropy
    MLP model({2, 4, 2}, Activations::Type::ReLU, Activations::Type::Softmax);

    // Training Data (XOR)
    Matrix X(2, 4, {0, 0, 1, 1,   // Feature 1
                    0, 1, 0, 1});  // Feature 2
    Matrix Y(2, 4, {1, 0, 0, 1,   // Class 0 (Label: 0)
                    0, 1, 1, 0});  // Class 1 (Label: 1)

    // Training Loop
    double lr = 0.1;
    for (int epoch = 0; epoch < 1000; ++epoch) {
        double loss = model.train_step(X, Y, lr);
        if (epoch % 100 == 0) {
            std::cout << "Epoch " << epoch << " | Loss: " << loss << std::endl;
        }
    }

    // Evaluation
    std::cout << "Final Accuracy: " << model.accuracy(X, Y) * 100 << "%" << std::endl;

    return 0;
}
```

## 🏗️ Technical Highlights

* **Backpropagation:** Pure manual implementation of the Chain Rule across dynamic layers.
* **Memory Management:** Strictly adheres to the **Rule of Zero**; leveraging STL containers for automated, leak-free resource handling.
* **Numerical Stability:** Implements the `max-subtraction` trick for Softmax and an `epsilon` offset for Cross-Entropy to prevent `NaN` or `inf` results.
