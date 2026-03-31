#include "Loss.h"
#include <cassert>
#include <cmath>

namespace Loss {
    // --- MSE Implementation ---

    double mse(const Matrix& output, const Matrix& target) {
        assert(output.rows() == target.rows() && output.cols() == target.cols() && "MSE: output and target dimensions must match!");
        
        size_t rows = output.rows();
        size_t cols = output.cols();
        size_t N = output.size(); // Total number of elements across the entire matrix
        
        double sum = 0.0;
        // Calculate the sum of squared differences without allocating new matrices
        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < cols; j++) {
                double diff = output(i, j) - target(i, j);
                sum += diff * diff;
            }
        }
        
        // Average over ALL elements
        return sum / N;
    }

    Matrix mse_derivative(const Matrix& output, const Matrix& target) {
        assert(output.rows() == target.rows() && output.cols() == target.cols() && "MSE derivative: output and target dimensions must match!");
        
        size_t N = output.size();
        
        // Step 1: Compute (Output - Target). This allocates memory once for the gradient matrix.
        Matrix res = output - target;
        
        // Step 2: Apply the chain rule scalar (2 / N) in-place for maximum performance.
        res *= (2.0 / N);
        
        return res;
    }


    // --- Cross-Entropy Implementation ---

    double cross_entropy(const Matrix& output, const Matrix& target) {
        assert(output.rows() == target.rows() && output.cols() == target.cols() && "CrossEntropy: dimensions must match!");
        
        size_t rows = output.rows();
        size_t cols = output.cols();
        double loss = 0.0;
        
        // Epsilon is a tiny number added to the logarithm input to prevent log(0) which yields -infinity.
        const double epsilon = 1e-15; 
        
        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < cols; j++) {
                // Optimization: In one-hot encoded targets, most values are 0.
                // 0 * log(x) is 0, so we only compute the log when the target is positive.
                if (target(i, j) > 0.0) {
                    loss -= target(i, j) * std::log(output(i, j) + epsilon);
                }
            }
        }
        
        // Average the loss over the batch size (number of columns)
        return loss / cols; 
    }

    Matrix softmax_cross_entropy_derivative(const Matrix& output, const Matrix& target) {
        assert(output.rows() == target.rows() && output.cols() == target.cols() && "Derivative: dimensions must match!");
        
        // The mathematical miracle of combining Softmax and Cross-Entropy:
        // The complex Jacobian matrices cancel out, leaving just: Output - Target.
        Matrix res = output - target; 
        
        // Average the gradient over the batch size to keep learning rates stable
        // regardless of how many samples are in the batch.
        res *= (1.0 / output.cols()); 
        
        return res;
    }
    
} // namespace Loss