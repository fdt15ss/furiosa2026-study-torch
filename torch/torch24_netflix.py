import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchinfo import summary

################# 랜덤 고정 ##################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
#############################################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device:', DEVICE)

# 1. 데이터 로드
path = './_data/netflix/'
train_csv = pd.read_csv(path + 'train.csv')
test_csv = pd.read_csv(path + 'test.csv')

# sklearn train_test_split 사용 (시계열이므로 shuffle=False 필수)
train_df, val_df = train_test_split(train_csv, test_size=0.2, shuffle=False)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

class Custom_Dataset(Dataset):
    def __init__(self, df, timesteps=30):
        self.train_csv = df

        # Dataset 내부에서 x만 min-max 스케일링
        self.x = self.train_csv.iloc[:, 1:4].to_numpy(np.float32)
        self.x = (self.x - np.min(self.x, axis=0)) / \
            (np.max(self.x, axis=0) - np.min(self.x, axis=0))

        self.y = self.train_csv['Close'].to_numpy(np.float32)
        self.timesteps = timesteps

    def __len__(self):
        return len(self.x) - self.timesteps

    def __getitem__(self, idx):
        x = self.x[idx : idx + self.timesteps]
        y = self.y[idx + self.timesteps]
        return x, y

# train / val Dataset 및 DataLoader 정의
timesteps = 30
train_dataset = Custom_Dataset(df=train_df, timesteps=timesteps)
val_dataset = Custom_Dataset(df=val_df, timesteps=timesteps)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# 데이터 shape 확인
for xb, yb in train_loader:
    print(f"x shape: {xb.shape}, dtype: {xb.dtype}") # [32, 30, 3]
    print(f"y shape: {yb.shape}, dtype: {yb.dtype}") # [32]
    break

# 2. 모델 정의
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn_layer1 = nn.LSTM(
            input_size=3,
            hidden_size=32,
            batch_first=True,
        )
        self.fc1 = nn.Linear(32, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _ = self.rnn_layer1(x)
        x = x[:, -1, :]
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = LSTM().to(DEVICE)
summary(model, (32, timesteps, 3))

# 3. 컴파일, 훈련 설정
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

def train(model, criterion, optimizer, loader):
    model.train()
    epoch_loss = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE).unsqueeze(1) # 차원 맞춤 (batch,) -> (batch, 1)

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
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE).unsqueeze(1)

            hypothesis = model(x_batch)
            loss = criterion(hypothesis, y_batch)

            epoch_loss += loss.item()

    return epoch_loss / len(loader)

EPOCH = 10
for epoch in range(1, EPOCH + 1):
    loss = train(model, criterion, optimizer, train_loader)
    val_loss = evaluate(model, criterion, val_loader)
    print(f'epoch: {epoch}, loss: {loss:.4f}, val_loss: {val_loss:.4f}')

# 4. 평가, 예측
loss = evaluate(model, criterion, val_loader)
print("==========================================")
print("최종 Loss (MSE) :", loss)
print("최종 RMSE :", np.sqrt(loss))
