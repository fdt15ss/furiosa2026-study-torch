import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

#1. 데이터
x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])

x_train = np.array([1,2,3,4,5,6,7])
y_train = np.array([1,2,3,4,5,6,7])

x_test = np.array([8,9,10])
y_test = np.array([8,9,10])

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print('torch :', torch.__version__, '사용 DEVICE :', DEVICE)

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)
x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)

x_train_mean = torch.mean(x_train, 0)
x_train_std = torch.std(x_train, 0)
x_train = (x_train - x_train_mean) / x_train_std
x_test_mean = torch.mean(x_test, 0)
x_test_std = torch.std(x_test, 0)
x_test = (x_test - x_test_mean) / x_test_std

#2. 모델구성
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 10),
    nn.Linear(10, 10),
    nn.Linear(10, 10),
    nn.Linear(10, 1)
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.001)

def train(model, criterion, optimizer, x_train, y_train):
    optimizer.zero_grad()

    hypothesis = model(x_train)

    loss = criterion(hypothesis, y_train)
    loss.backward()

    optimizer.step()

    return loss.item()

epochs = 500
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epoch : {}, loss : {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x_test, y_test):
    model.eval()

    with torch.no_grad():
        y_predict = model(x_test)
        loss2 = criterion(y_predict, y_test)
    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

result = model(((torch.Tensor([[11]]).to(DEVICE) - x_train_mean)/x_train_std))
print("[[11]]의 예측값 :", result)
print("[[11]]의 예측값 :", result.detach().cpu().numpy())