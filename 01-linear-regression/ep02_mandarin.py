area = 70

def predict(area, w, b):
    return w * area + b

print(predict(area, w=1.5, b=0))
print(predict(area, w=2, b=0))
print(predict(area, w=2, b=10))
