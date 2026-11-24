area = 1_400

def predict(area, w, b):
    return w * area + b

print(predict(area, w=150, b=0))
print(predict(area, w=200, b=0))
print(predict(area, w=200, b=20_000))
