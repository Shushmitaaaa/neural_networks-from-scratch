from neuron import neuron
from activation import relu_layer, sigmoid_layer, tanh_layer

#without activation
def layer(inputs, weights, biases):
    layer_output = []
 
    for neuron_weights, neuron_bias in zip(weights, biases):
        output = neuron(inputs, neuron_weights, neuron_bias)
        layer_output.append(output)
 
    return layer_output

#with activation
def layer_relu(inputs, weights, biases):
    raw = layer(inputs, weights, biases)
    return relu_layer(raw)
 
def layer_sigmoid(inputs, weights, biases):
    raw = layer(inputs, weights, biases)
    return sigmoid_layer(raw)
 
def layer_tanh(inputs, weights, biases):
    raw = layer(inputs, weights, biases)
    return tanh_layer(raw)

if __name__ == "__main__":
 
    inputs = [5, 7, 3]
 
    # 4 neurons in this layer → each has 3 weights (one per input)
    weights = [
        [ 0.8,  0.5,  0.3],   # neuron 1
        [ 0.2,  0.9,  0.1],   # neuron 2
        [-0.5, -0.1, -0.8],   # neuron 3  ← negative weights
        [ 0.3,  0.4,  0.7],   # neuron 4
    ]
    biases = [0.1, 0.2, 0.3, 0.4]
 
 
    print("=== Raw Layer (no activation) ===")
    raw_output = layer(inputs, weights, biases)
    print(f"inputs : {inputs}")
    print(f"output : {[round(v, 3) for v in raw_output]}")
    # neuron 3 will be negative
 
    print()
 
    print("=== Layer with ReLU ===")
    relu_output = layer_relu(inputs, weights, biases)
    print(f"output : {[round(v, 3) for v in relu_output]}")
    # neuron 3's negative value is now 0
 
    print()
 
    print("=== Layer with Sigmoid ===")
    sigmoid_output = layer_sigmoid(inputs, weights, biases)
    print(f"output : {[round(v, 4) for v in sigmoid_output]}")
    # all values now between 0 and 1
 
    print()
 
    print("=== Chaining layers (output of layer1 → input of layer2) ===")
    # layer 1: 4 neurons, takes 3 inputs
    weights_l1 = [
        [0.8, 0.5, 0.3],
        [0.2, 0.9, 0.1],
        [0.5, 0.1, 0.8],
        [0.3, 0.4, 0.7],
    ]
    biases_l1 = [0.1, 0.2, 0.3, 0.4]
 
    # layer 2: 2 neurons, takes 4 inputs (from layer 1)
    weights_l2 = [
        [0.6, 0.1, 0.9, 0.3],
        [0.2, 0.8, 0.4, 0.7],
    ]
    biases_l2 = [0.1, 0.2]
 
    output_l1 = layer_relu(inputs, weights_l1, biases_l1)
    output_l2 = layer_relu(output_l1, weights_l2, biases_l2)
 
    print(f"input       : {inputs}")
    print(f"after layer1: {[round(v, 3) for v in output_l1]}")
    print(f"after layer2: {[round(v, 3) for v in output_l2]}")