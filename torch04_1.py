import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

#1. 데이터
x = np.array([1,2,3])
y = np.array([1,2,3])

# x = torch.FloatTensor(x)
# print(x)
# print(x.shape)
# print(x.size())

x = torch.FloatTensor(x).unsqueeze(1)
print(x)
print(x.shape)  # torch.Size([3, 1])
print(x.size()) # torch.Size([3, 1])

y = torch.FloatTensor(y).unsqueeze(1)
print(y.size()) # torch.Size([3, 1])

# 요즘엔 요거 쓴다.
# x = torch.tensor(x, dtype=torch.float32)
# y = torch.tensor(y, dtype=torch.float32)
# print(x)
# print(x.size())

# model = Sequential()
# model.add(Dense(1, input_dim=1)) # 아웃풋, 인풋
model = nn.Linear(1, 1) # 인풋, 아웃풋

#3. 컴파일, 훈련
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters(), lr=0.01)
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)
    loss = criterion(hypothesis, y) # loss = mse() 시그마(y - hypothesis)^2/n
    loss.backward() # 기울기(gradient)값까지만 계산.

    optimizer.step()    # 가중치 갱신이 들어간다~

    return loss.item()

epochs = 100
for epoch in range(1, epochs+ 1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch : {}, loss : {}".format(epoch, loss))