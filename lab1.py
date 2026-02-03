import numpy as np

# 1. Activation Function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# 2. Input Data (AND Gate)
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y = np.array([[0],
              [0],
              [0],
              [1]])

# 3. Initialization
np.random.seed(42)
learning_rate = 0.1
input_neurons = 2
hidden_neurons = 2
output_neurons = 1

# Weights and Biases
W1 = np.random.uniform(size=(input_neurons, hidden_neurons))
b1 = np.random.uniform(size=(1, hidden_neurons))
W2 = np.random.uniform(size=(hidden_neurons, output_neurons))
b2 = np.random.uniform(size=(1, output_neurons))

# 4. Training Loop
epochs = 200   # Increase this if loss doesn't decrease enough

for i in range(epochs):
    # --- Feedforward ---
    hidden_layer_input = np.dot(X, W1) + b1
    hidden_layer_output = sigmoid(hidden_layer_input)

    output_layer_input = np.dot(hidden_layer_output, W2) + b2
    predicted_output = sigmoid(output_layer_input)

    # --- Backpropagation ---
    # Output Layer Error
    error = y - predicted_output
    d_predicted_output = error * sigmoid_derivative(predicted_output)

    # Hidden Layer Error
    error_hidden_layer = d_predicted_output.dot(W2.T)
    d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_output)

    # --- Update Weights ---
    W2 += hidden_layer_output.T.dot(d_predicted_output) * learning_rate
    b2 += np.sum(d_predicted_output, axis=0, keepdims=True) * learning_rate

    W1 += X.T.dot(d_hidden_layer) * learning_rate
    b1 += np.sum(d_hidden_layer, axis=0, keepdims=True) * learning_rate

    # Print loss every 20 epochs
    if i % 20 == 0:
        loss = np.mean(np.square(y - predicted_output))
        print(f"Epoch {i} | Loss: {loss:.4f}")

# 5. Final Output
print("\nFinal Predicted Output:")
print(predicted_output)

print("\nRounded Output:")
print(np.round(predicted_output))
