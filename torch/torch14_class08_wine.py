import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random

SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device : ', DEVICE)

#1. 데이터
datasets = load_wine()
x = datasets.data
y = datasets.target
print(x.shape) # (178, 13)
# print(np.unique(y, return_counts=True))
# # (array([0, 1, 2]), array([59, 71, 48]))
print(np.unique_counts(y))
# UniqueCountsResult(values=array([0, 1, 2]), counts=array([59, 71, 48]))


x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=SEED,
    stratify=y
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)

#2 모델 구성
class Model(nn.Module):
    def __init__(self, input_dim, output_dim, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.linear1 = nn.Linear(input_dim, 32)
        self.linear2 = nn.Linear(32, 32)
        self.linear3 = nn.Linear(32, 32)
        self.linear4 = nn.Linear(32, 16)
        self.linear5 = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear3(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear4(x)
        x = self.relu(x)
        x = self.linear5(x)
        return x

model = Model(13, 3).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)
def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y)
    loss.backward()
    optimizer.step()
    return loss.item()

epochs = 500

for epoch in range(1, 1 + epochs):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print(f"EPOCH : {epoch}, LOSS : {loss}")

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval() # dropout, 배치노말라이제이션 빠짐

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y)
        y_pred = torch.argmax(y_pred, 1)
        acc = accuracy_score(y.cpu(), y_pred.cpu())

        print("acc :", acc)

    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)

print("LOSS :", last_loss)

# acc : 0.9722222222222222
# LOSS : 0.2834513187408447