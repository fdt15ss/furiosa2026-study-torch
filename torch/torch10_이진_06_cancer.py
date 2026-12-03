import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 device :', DEVICE)
# torch : 2.15.0+cu132 사용 device : cuda

#1. 데이터
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.75,
    random_state=4333,
    stratify=y,
)

print('x_train :', x_train)
print('x_test :', x_test)
print('y_train :', y_train)
print('y_test :', y_test)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print("========================================================")
print(x_train.dtype)
print(x_train.shape, y_train.shape)
print(x_test.size(), y_test.size())
print(type(x_train))
print("========================================================")
# torch.float32
# torch.Size([426, 30]) torch.Size([426, 1])
# torch.Size([143, 30]) torch.Size([143, 1])
# <class 'torch.Tensor'>

#2. 모델구성
model = nn.Sequential(
    nn.Linear(30, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.SiLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 1),
    nn.Sigmoid(),
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x_train, y_train):
    optimizer.zero_grad()

    hypothesis = model(x_train)

    loss = criterion(hypothesis, y_train)
    loss.backward()

    optimizer.step()

    return loss.item()

epochs = 100
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print(f"epoch : {epoch}, loss : {loss:.6f}")

#4. 평가, 예측
def evaluate(model, criterion, x_test, y_test):
    model.eval()

    with torch.no_grad():
        y_predict = model(x_test)
        loss2 = criterion(y_predict, y_test)
    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)


# accuracy_score 사용해서 acc 출력
y_predict = model(x_test)
# print(y_predict.dtype) # torch.float32
# print(type(y_predict)) # <class 'torch.Tensor'>
# print(y_predict[0]) # tensor([0.], device='cuda:0', grad_fn=<SelectBackward0>)
y_predict = y_predict.detach().cpu().numpy()
# print(y_predict[:20]) 
y_predict = np.round(y_predict)
# print(y_predict[:20])

y_test = y_test.detach().cpu().numpy()

acc = accuracy_score(y_test, y_predict)
print('acc :', acc)