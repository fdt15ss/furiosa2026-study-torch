# 18 카피

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
import random
from torch.utils.data import TensorDataset, DataLoader
from torchvision.datasets import MNIST

# import warnings
# warnings.filterwarnings('ignore')

################# 랜덤 고정 ##################
SEED = 333
random.seed(SEED) # python 고정
np.random.seed(SEED)  # numpy 고정
torch.manual_seed(SEED)  # torch 고정
torch.cuda.manual_seed(SEED)  # cuda 고정
#############################################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device:', DEVICE)

#1. 데이터
datasets = np.array([1,2,3,4,5,6,7,8,9,10])

x = np.array([[1,2,3],
             [2,3,4],
             [3,4,5],
             [4,5,6],
             [5,6,7],
             [6,7,8],
             [7,8,9],
             ])
y= np.array([4,5,6,7,8,9,10])

print(x.shape, y.shape)

x= x.reshape(x.shape[0], x.shape[1], 1)     # (7, 3, 1)
print(x.shape) # (7, 3, 1) # 배치사이즈(샘플 수), 타임스텝, 유닛(input_dim)

###01. 토치로 바꾼다.
x = torch.tensor(x, dtype=torch.float32).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(DEVICE)

###02. xy합친다.
from torch.utils.data import TensorDataset
train_set = TensorDataset(x,y)

###03. 배치를 는다.
train_loader = DataLoader(train_set, batch_size=2, shuffle=True)

aaa = iter(train_loader)
bbb = next(aaa)
print(bbb)

#2. 모델
class RNN(nn.Module):
    def __init__(self):
        super().__init__()
                              #unit    # (timesteps, input_dim)
        # model.add(SimpleRNN(32, input_shape=3,1))
        self.rnn_layer1 = nn.RNN(
            input_size=1,   # (input_dim)
            hidden_size=32, # 우리가 아는 아웃풋노드의 갯수(Unit)
            batch_first=True,
            # True(batch, timesteps, input_dim)
            # False(timesteps, batch, input_dim) # 디폴트.
        )
        # self.rnn_layer1 = nn.RNN(1, 32, batch_first=True)
        self.fc1 = nn.Linear(32*3, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _ = self.rnn_layer1(x) # _는 히든 스테이트 (2, 3, 32)

        #1. reshape 잘돌아가 
        x = x.reshape(-1, 3 * 32) # (2, 3*32)
        
        #2. view : 에러 (view는 연속적 메모리 데이터만 해당)
        # x = x.view(-1, 3 * 32) # (2, 3*32)

        #3. contiguous를 이용해서 연속적인 메모리라고 인식.
        x = x.contiguous()
        x = x.view(-1, 3 * 32)
        
        # x = x[:, -1, :]
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

model = RNN().to(DEVICE)

from torchinfo import summary

summary(model, (2, 3, 1))

############### 맹그러봐 ####################

#3 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, criterion, optimizer, loader):
    epoch_loss = 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()

        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(loader)

def evaluate(model, criterion, loader):
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

            hypothesis = model(x_batch)
            loss = criterion(hypothesis, y_batch)

            epoch_loss +=loss.item()

        return epoch_loss / len(loader)

EPOCH = 100
for epoch in range(1, EPOCH + 1):
    loss = train(model, criterion, optimizer, train_loader)
    print(f'epoch : {epoch}, loss : {loss:4f}')

#4. 평가, 예측
loss = evaluate(model, criterion, train_loader)  # loader 인자 추가!
print('최종 loss :', loss)

# 8, 9, 10 예측하기
x_predict = np.array([[8, 9, 10]]) # (1, 3)
x_predict = x_predict.reshape(1, 3, 1) # (batch=1, timesteps=3, input_size=1)
x_predict = torch.tensor(x_predict, dtype=torch.float32).to(DEVICE)

model.eval()
with torch.no_grad():
    y_predict = model(x_predict)
    print('[8, 9, 10]의 예측값 :', y_predict.item())