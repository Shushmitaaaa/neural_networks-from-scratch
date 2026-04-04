from layer import layer_relu, layer_sigmoid
import random


#generates random weights
def random_weights(n_neurons, n_inputs):

    return [
        [random.uniform(-1, 1) for _ in range(n_inputs)]
        for _ in range(n_neurons)
    ]

#generates random biases 
def random_biases(n_neurons):
    """One bias per neuron."""
    return [random.uniform(-1, 1) for _ in range(n_neurons)]

class NeuralNetwork:
 
    def __init__(self, n_inputs, n_hidden, n_outputs):
       
        random.seed(42)   # so weights are same every run (easier to debug)
 
        # layer 1: input → hidden 
        self.w1 = random_weights(n_hidden, n_inputs)
        self.b1 = random_biases(n_hidden)
 
        #  layer 2: hidden → hidden 
        self.w2 = random_weights(n_hidden, n_hidden)
        self.b2 = random_biases(n_hidden)
 
        #  output layer: hidden → output 
        self.w3 = random_weights(n_outputs, n_hidden)
        self.b3 = random_biases(n_outputs)
 
 
    def forward(self, inputs):
 
        # step 1: input → hidden layer 1
        out1 = layer_relu(inputs, self.w1, self.b1)
 
        # step 2: hidden layer 1 → hidden layer 2
        out2 = layer_relu(out1, self.w2, self.b2)
 
        # step 3: hidden layer 2 → output
        # sigmoid because we want a value between 0 and 1
        out3 = layer_sigmoid(out2, self.w3, self.b3)
 
        return out3
 
 
    def summary(self):
        """Print the network shape so you can see what's inside."""
        print("=== Network Summary ===")
        print(f"Layer 1 (hidden) : {len(self.w1)} neurons, {len(self.w1[0])} inputs each")
        print(f"Layer 2 (hidden) : {len(self.w2)} neurons, {len(self.w2[0])} inputs each")
        print(f"Output layer     : {len(self.w3)} neurons, {len(self.w3[0])} inputs each")
        print(f"Activation       : relu (hidden), sigmoid (output)")
        

if __name__ == "__main__":
 
    net = NeuralNetwork(n_inputs=3, n_hidden=4, n_outputs=1)
 
    net.summary()
    print()
 
    # ── single student ──
    print("=== Single Student Prediction ===")
    student = [5, 7, 3]    # hours studied, hours slept, classes attended
    prediction = net.forward(student)
    print(f"input      : {student}")
    print(f"prediction : {round(prediction[0], 4)}")
    print(f"meaning    : {round(prediction[0]*100, 1)}% chance of passing")
 
    print()
 
    # ── multiple students ──
    print("=== Multiple Students ===")
    students = [
        [9, 8, 5],    # very prepared student
        [5, 7, 3],    # average student
        [1, 4, 1],    # unprepared student
    ]
    labels = ["very prepared", "average", "unprepared"]
 
    for student, label in zip(students, labels):
        pred = net.forward(student)
        print(f"{label:>15} {student} → {round(pred[0]*100, 1)}% chance of passing")
 
    print()