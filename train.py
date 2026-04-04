from network import NeuralNetwork
from loss import bce, bce_total

def compute_gradient(net, inputs_list, actuals, weight_matrix, i, j):
    nudge = 1e-4   # tiny nudge (0.0001)
 
    # loss before nudge
    predictions_before = [net.forward(inp)[0] for inp in inputs_list]
    loss_before = bce_total(predictions_before, actuals)
 
    # nudge the weight up slightly
    weight_matrix[i][j] += nudge
 
    # loss after nudge
    predictions_after = [net.forward(inp)[0] for inp in inputs_list]
    loss_after = bce_total(predictions_after, actuals)
 
    # put weight back
    weight_matrix[i][j] -= nudge
 
    # gradient = how much loss changed per unit nudge
    gradient = (loss_after - loss_before) / nudge
    return gradient
 

 
def train_step(net, inputs_list, actuals, learning_rate):
 
    # go through every layer's weights and biases
    all_params = [
        (net.w1, net.b1),
        (net.w2, net.b2),
        (net.w3, net.b3),
    ]
 
    for weights, biases in all_params:
 
        # update every weight in this layer
        for i in range(len(weights)):
            for j in range(len(weights[i])):
                grad = compute_gradient(net, inputs_list, actuals, weights, i, j)
                weights[i][j] -= learning_rate * grad
                # move OPPOSITE to gradient (downhill)
 
        # update every bias in this layer
        for i in range(len(biases)):
            nudge = 1e-4
            predictions_before = [net.forward(inp)[0] for inp in inputs_list]
            loss_before = bce_total(predictions_before, actuals)
 
            biases[i] += nudge
 
            predictions_after = [net.forward(inp)[0] for inp in inputs_list]
            loss_after = bce_total(predictions_after, actuals)
 
            biases[i] -= nudge
 
            grad = (loss_after - loss_before) / nudge
            biases[i] -= learning_rate * grad
 
 

 
def train(net, inputs_list, actuals, learning_rate=0.1, epochs=100):
    print(f"training for {epochs} epochs...")
    print(f"{'epoch':>6}  {'loss':>10}  {'predictions'}")
    print("-" * 55)
 
    for epoch in range(epochs):
 
        # one training step - updates all weights
        train_step(net, inputs_list, actuals, learning_rate)
 
        # calculate current loss
        predictions = [net.forward(inp)[0] for inp in inputs_list]
        loss = bce_total(predictions, actuals)
 
        # print progress every 10 epochs
        if epoch % 10 == 0:
            preds_rounded = [round(p, 3) for p in predictions]
            print(f"{epoch:>6}  {loss:>10.4f}  {preds_rounded}")
 
    print("-" * 55)
    print("training done!")
    return net
 
 
if __name__ == "__main__":
 
    # ── training data ──
    
    inputs_list = [
        [9, 8, 5],  
        [7, 7, 4],   
        [5, 6, 3],   
        [3, 5, 2],   
        [1, 4, 1],   
        [2, 3, 1],   
    ]
 
    actuals = [1, 1, 1, 0, 0, 0]   # 1=passed, 0=failed
 
    #  build network 
    net = NeuralNetwork(n_inputs=3, n_hidden=4, n_outputs=1)
 
    # predictions BEFORE training 
    print("=== Before Training ===")
    for inp, actual in zip(inputs_list, actuals):
        pred = net.forward(inp)[0]
        print(f"input={inp}  predicted={round(pred,3)}  actual={actual}")
 
    print()
 
    #train 
    print("=== Training ===")
    net = train(net, inputs_list, actuals, learning_rate=0.1, epochs=1000)
 
    print()
 
    # ── predictions AFTER training ──
    print("=== After Training ===")
    correct = 0
    for inp, actual in zip(inputs_list, actuals):
        pred = net.forward(inp)[0]
        predicted_label = 1 if pred >= 0.5 else 0
        is_correct = "C" if predicted_label == actual else "W"
        print(f"input={inp}  predicted={round(pred,3)}  actual={actual}  {is_correct}")
        if predicted_label == actual:
            correct += 1
 
    print()
    print(f"accuracy: {correct}/{len(inputs_list)} correct")