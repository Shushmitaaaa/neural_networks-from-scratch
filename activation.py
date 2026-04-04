
# Activation functions - applied AFTER summationneuron maths
# They decide whether a neuron should "fire" or not
# Without these, stacking layers is useless (they'd all collapse into one)

# Without activation: output = w*x + b  (just a straight line/linear, boring)
# With activation: output = f(w*x + b)  (can learn curves, complex patterns/basically introducing non-linearity to the input)


#  ReLU  (most popullar, mostly used in hidden layers)
#  formula: max(0, x)
#  if x is negative → output 0  (neuron is "off")
#  if x is positive → output x  (neuron is "on")


def relu(x):
    return max(0, x)

def relu_layer(values):
    """Apply relu to every value in a list (entire layer at once)"""
    return [relu(v) for v in values]


# 2. Sigmoid  (used for binary yes/no predictions)
#    formula: 1 / (1 + e^(-x))
#    squishes ANY number into range (0, 1)
#    useful for output layer when predicting probability


import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_layer(values):
    """Apply sigmoid to every value in a list"""
    return [sigmoid(v) for v in values]

# Tanh  (similar to sigmoid but range is (-1, 1))
# formula: (e^x - e^(-x)) / (e^x + e^(-x))
# centered at 0, so it trains a bit faster than sigmoid

def tanh(x):
    return math.tanh(x)

def tanh_layer(values):
    """Apply tanh to every value in a list"""
    return [tanh(v) for v in values]


# activation | output range | use when
# -----------|--------------|-------------------------------
# relu       | (0, ∞)       | hidden layers (default choice)
# sigmoid    | (0, 1)       | output layer, binary prediction
# tanh       | (-1, 1)      | hidden layers, RNNs


if __name__ == "__main__":

    test_values = [-5, -1, 0, 1, 5]

    print("=== ReLU ===")
    print("input → output")
    for v in test_values:
        print(f"  {v:>4}  →  {relu(v)}")

    print()

    print("=== Sigmoid ===")
    print("input → output  (notice: always between 0 and 1)")
    for v in test_values:
        print(f"  {v:>4}  →  {sigmoid(v):.4f}")

    print()

    print("=== Tanh ===")
    print("input → output  (notice: always between -1 and 1)")
    for v in test_values:
        print(f"  {v:>4}  →  {tanh(v):.4f}")

    print()

    print("=== Applying relu_layer to a whole layer ===")
    layer_output = [3.2, -1.5, 0.0, 2.1, -0.8]
    print(f"before relu: {layer_output}")
    print(f"after relu : {relu_layer(layer_output)}")
    # notice: negatives become 0, positives stay