import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print('torch :', torch.__version__, '사용 DEVICE :', DEVICE)

#1. 데이터
x = np.array([range(10), range(21,31), range(201,211)]).T
y = np.array([[1,2,3,4,5,6,7,8,9,10],
              [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]]).transpose()
print(x.shape, y.shape) # (10, 3) (10, 2)

x = torch.FloatTensor(x).to(DEVICE)
y = torch.FloatTensor(y).to(DEVICE)

x_mean = torch.mean(x, 0)
x_std = torch.std(x, 0)
x = (x - x_mean) / x_std

# [실습]
# [10, 31, 211]의 예측값.
# 요구사항 [11.00, 0.00]

#2. 모델구성
model = nn.Sequential(
    nn.Linear(3, 5),
    nn.Linear(5, 10),
    nn.Linear(10, 10),
    nn.Linear(10, 10),
    nn.Linear(10, 2)
).to(DEVICE)


#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr = 0.001)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)
    loss.backward()

    optimizer.step()

    return loss.item()

epochs = 500
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch : {}, loss : {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)
    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss :", last_loss)

result = model(((torch.Tensor([[10, 31, 211]]).to(DEVICE) - x_mean)/x_std))
print("[[10, 31, 211]]의 예측값 :", result)
print("[[10, 31, 211]]의 예측값 :", result.detach().cpu().numpy())