
def neuron_single(input, weight, bias):
    output = (input * weight) + bias
    return output


#multiple inputs+weights
def neuron(inputs, weights, bias):
   
    total = 0
    for i in range(len(inputs)):
        total += inputs[i] * weights[i]
    total += bias
    return total


if __name__ == "__main__":

    print("=== Single Input Neuron ===")
    hours_studied = 5
    weight = 0.8
    bias   = 0.1
    result = neuron_single(hours_studied, weight, bias)
    print(f"input: {hours_studied} | weight: {weight} | bias: {bias}")
    print(f"output: {result}")           # expected: 4.1

    print()

    print("=== Multiple Input Neuron ===")
    inputs  = [5,   7,   3  ]           # hours studied, hours slept, classes attended
    weights = [0.8, 0.5, 0.3]           # how important each feature is
    bias    = 0.1

    result = neuron(inputs, weights, bias)
    print(f"inputs : {inputs}")
    print(f"weights: {weights}")
    print(f"bias   : {bias}")
    print(f"output : {result}")          # expected: 5.1

    print()

    #  play with weights 
    print("=== What happens when we change weights? ===")
    for w0 in [0.1, 0.5, 0.9]:
        weights = [w0, 0.5, 0.3]
        out = neuron(inputs, weights, bias)
        print(f"weight[0]={w0} → output={out:.3f}")