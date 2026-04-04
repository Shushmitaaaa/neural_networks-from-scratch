def mse(prediction, actual):
    return (prediction - actual) ** 2 #squaring the error so that negative and positives do not end up cancelling each other
 
#mostly used when you jave continuous numbers as output 
def mse_total(predictions, actuals):
    total = 0
    for pred, actual in zip(predictions, actuals):
        total += mse(pred, actual)
    return total / len(predictions) 

#BCE-BINARY CROSS ENTROPY -mostly usd when the output is yes/no , 0/1(mostly binary)
import math
 
def bce(prediction, actual):
   #formula: -(actual * log(prediction) + (1 - actual) * log(1 - prediction))
   # we add max and min to prevent log(0) which is undefined
    prediction = max(1e-7, min(1 - 1e-7, prediction))
    return -(actual * math.log(prediction) + (1 - actual) * math.log(1 - prediction))
 
 
def bce_total(predictions, actuals):
    
    total = 0
    for pred, actual in zip(predictions, actuals):
        total += bce(pred, actual)
    return total / len(predictions)

if __name__ == "__main__":
 
    print("=== MSE - Single Prediction ===")
    prediction = 0.3  
    actual     = 1.0   
 
    loss = mse(prediction, actual)
    print(f"predicted : {prediction}")
    print(f"actual    : {actual}")
    print(f"loss      : {loss}")    
 
    print()
 
    print("=== MSE - Perfect Prediction ===")
    loss = mse(1.0, 1.0)
    print(f"loss when perfect: {loss}")  
 
    print()
 
    print("=== MSE - Multiple Students ===")
    predictions = [0.3, 0.9, 0.6]   
    actuals     = [1.0, 1.0, 0.0]   
 
    for i, (p, a) in enumerate(zip(predictions, actuals)):
        print(f"student {i+1}: predicted={p}  actual={a}  loss={mse(p,a):.4f}")
 
    total_loss = mse_total(predictions, actuals)
    print(f"average loss across all students: {total_loss:.4f}")
 
    print()

    print("=== BCE - Single Prediction ===")
    # student passed (actual=1), network predicted 90% chance
    loss_good = bce(0.9, 1)
    # student passed (actual=1), network predicted 10% chance
    loss_bad  = bce(0.1, 1)
 
    print(f"pred=0.9, actual=1 → loss={loss_good:.4f}  (low, good prediction)")
    print(f"pred=0.1, actual=1 → loss={loss_bad:.4f}  (high, bad prediction)")
 
    print()

    #notice how loss changes as your prediction nears to 1 (actual value)
    actual = 1.0
    print(f"actual = {actual}")
    for pred in [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
        print(f"  pred={pred} → mse={mse(pred,actual):.4f}  bce={bce(pred,actual):.4f}")
 