# study 09-3 카피

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print('torch :', torch.__version__, '사용 DEVICE :', DEVICE)

#1. 데이터
x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])

# [검색] train과 test를 섞어서 7:3 나눈다
# 힌트 : 사이킷런
# 정확한 판단을 위해 작업한다.
x_train, x_test, y_train, y_test = train_test_split(
    x, y,   # 데이터
    train_size=0.7, # 훈련셋 70%
    # test_size=0.3,  
    # shuffle=True,   # 디폴트 섞는다.
    random_state=333,  # 랜덤 시드 고정
)
print('x_train:', x_train)
print('x_test:', x_test)
print('y_train:', y_train)
print('y_test:', y_test)

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)
x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)

x_train_mean = torch.mean(x_train)
x_train_std = torch.std(x_train)
x_train = (x_train - x_train_mean) / x_train_std
x_test = (x_test - x_train_mean) / x_train_std


#2. 모델
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 10),
    nn.Linear(10, 10),
    nn.Linear(10, 10),
    nn.Linear(10, 1)
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, criterion, optimizer, x_train, y_train):
    optimizer.zero_grad()

    hypothesis = model(x_train)
    loss = criterion(hypothesis, y_train)
    loss.backward()

    optimizer.step()

    return loss.item()

epochs = 1000
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print(f"epoch : {epoch}, loss : {loss:.4f}")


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
