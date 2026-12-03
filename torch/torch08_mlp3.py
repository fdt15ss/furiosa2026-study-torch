import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print('torch :', torch.__version__, '사용 DEVICE :', DEVICE)


#1. 데이터
x = np.array(range(10))
y = np.array([[1,2,3,4,5,6,7,8,9,10],
              [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
              [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]).transpose()

# 맹그러봐 #######################################################

# 힌트
# 1. with torch.no_grad()
    #.cpu().numpy()

# 2.    .detach().cpu().numpy()

#################################################################

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
y = torch.FloatTensor(y).to(DEVICE)

x_mean = torch.mean(x)
x_std = torch.std(x)
x = (x - x_mean)/ x_std

#2. 모델
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 10),
    nn.Linear(10, 5),
    nn.Linear(5, 3),
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()    # 손실함수
optimizer = optim.SGD(model.parameters(), lr=0.001)  # loss를 weight로 미분해서 가중치를 갱신하는 것.

def train(model, criterion, optimizer, x, y):
    # model.train() # 훈련모드(디폴트)
    optimizer.zero_grad()

    hypothesis = model(x)
    loss = criterion(hypothesis, y) # loss = mse() 시그마(y - hypothesis)^2/n
    loss.backward() # 기울기(gradient)값까지만 계산. 토치는 그라디언트가 누적이 된다.

    optimizer.step()    # 가중치 갱신이 들어간다~

    return loss.item()

epochs = 500
for epoch in range(1, epochs+ 1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch : {}, loss : {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()    # 평가 모드.

    with torch.no_grad(): # 안전하게
        
        y_predict = model(x)
        loss2 = criterion(y, y_predict)
    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss :", last_loss)


result = model(((torch.Tensor([[10]]).to(DEVICE) - x_mean)/x_std))
print("[[10]]의 예측값 :", result)
print("[[10]]의 예측값 :", result.detach().cpu().numpy()) # numpy는 gpu 안됨