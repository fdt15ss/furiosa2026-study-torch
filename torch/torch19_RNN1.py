# 18 카피

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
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
        )
        self.fc1 = nn.Linear(3*32, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _ = self.rnn_layer1(x) # 히든 스테이트 (2, 3, 32)
        x = x.reshape(-1, 3 * 32) # (2, 3*32)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

model = RNN().to(DEVICE)

from torchinfo import summary

summary(model, (2, 3, 1))