#include <iostream>
#include <vector>
#include <iomanip>
#include "MLP.h" 
#include "Matrix.h"

int main() {
    std::cout << "==========================================\n";
    std::cout << "🚀 Initializing SimpleDL-Cpp Engine...\n";
    std::cout << "==========================================\n\n";

    // --- 1. Preparing Training Data (XOR Problem) ---
    // Deep Learning Rule: Each column represents a single sample (Batch Size = 4)
    // X dimensions: [2 x 4] (2 features, 4 samples)
    Matrix X(2, 4, {
        0.0, 0.0, 1.0, 1.0,  // Feature 1
        0.0, 1.0, 0.0, 1.0   // Feature 2
    });

    // Y dimensions: [2 x 4] (2 classes, 4 samples, One-Hot encoded)
    // Row 1 represents the probability of "Class 0", Row 2 represents "Class 1"
    Matrix Y(2, 4, {
        1.0, 0.0, 0.0, 1.0,  // True labels for Class 0
        0.0, 1.0, 1.0, 0.0   // True labels for Class 1
    });


    // --- 2. Building the Neural Network (MLP) ---
    // Architecture: 2 (Input) -> 8 (Hidden) -> 2 (Output/Classes)
    // Activations: ReLU for hidden layers, Softmax for the output layer
    // Loss Function: Cross-Entropy
    std::vector<size_t> architecture = {2, 8, 2};
    MLP model(architecture, 
              Activations::Type::ReLU, 
              Activations::Type::Softmax, 
              Loss::Type::CrossEntropy);

    std::cout << "Model Architecture: 2 -> 8 -> 2" << std::endl;
    std::cout << "Training Started. Target Task: XOR Gate\n\n";


    // --- 3. Training Loop ---
    int epochs = 2000;          // Number of training iterations
    double learning_rate = 0.1; // Learning rate step size

    for (int epoch = 0; epoch <= epochs; ++epoch) {
        // Core step: Forward pass + Loss calculation + Backward pass + Weight update
        double loss = model.train_step(X, Y, learning_rate);

        // Log monitoring information every 200 epochs
        if (epoch % 200 == 0) {
            std::cout << "Epoch " << std::setw(4) << epoch 
                      << " | Loss: " << std::fixed << std::setprecision(6) << loss 
                      << std::endl;
        }
    }


    // --- 4. Evaluating the Model ---
    std::cout << "\n==========================================\n";
    std::cout << "🎯 Training Completed! Evaluating Results:\n";
    std::cout << "==========================================\n";

    // Print and compare prediction results
    std::vector<size_t> predictions = model.predict(X);
    std::vector<size_t> true_labels = Y.argmax();

    for (size_t i = 0; i < predictions.size(); ++i) {
        std::cout << "Sample " << i << " -> "
                  << "True: Class " << true_labels[i] 
                  << " | Predicted: Class " << predictions[i];
        
        if (predictions[i] == true_labels[i]) {
            std::cout << "  ✅\n";
        } else {
            std::cout << "  ❌\n";
        }
    }

    // Print the final calculated accuracy
    double acc = model.accuracy(X, Y);
    std::cout << "\nFinal Accuracy: " << acc * 100.0 << "%\n";
    std::cout << "==========================================\n";

    return 0;
}