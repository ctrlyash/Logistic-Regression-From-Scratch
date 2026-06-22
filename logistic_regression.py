import numpy as np
def predict(x, w, c):
    z = np.dot(x, w) + c
    return 1/(1 + np.exp(-z))

def loss(y_actual, y_predicted):
    
    return np.mean(-(y_actual*np.log(y_predicted) + (1-y_actual)*np.log(1-y_predicted)))

def gradient_descent(x, y, w, c, lr):
    
    y_predicted = predict(x, w, c)
    dw = np.dot(x.T, (y_predicted - y)) / len(y)
    dc = np.sum(y_predicted - y) / len(y)
    w = w - lr * dw
    c = c - lr * dc
    return w, c

def train(x, y, lr, epochs):
    w = np.zeros(x.shape[1])
    c = 0
    losses = []
    for i in range(epochs):
        w, c = gradient_descent(x, y, w, c, lr)
        current_loss = loss(y, predict(x, w, c))
        losses.append(current_loss)
        if i % 100 == 0:
            print(f"Epoch {i} Loss: {current_loss}")
    return w, c, losses