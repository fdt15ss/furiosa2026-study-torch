# 16-1 카피
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
import random
from torch.utils.data import TensorDataset, DataLoader, Dataset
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
path = './_data/torch/'
train_dataset = MNIST(path, train = True, download = True)
test_dataset = MNIST(path, train = False, download = True)


image, label = train_dataset[59999]

x_train, y_train = train_dataset.data/255., train_dataset.targets
x_test, y_test = test_dataset.data/255., test_dataset.targets

x_train = x_train.unsqueeze(1)
x_test = x_test.unsqueeze(1)
y_train = y_train.long()
y_test = y_test.long()
print(x_train.shape, x_test.size())
print(y_train.dtype, y_test.dtype)



#0001. xy 합친다.
# train_dset = TensorDataset(x_train, y_train)
# test_dset = TensorDataset(x_test, y_test)
# 커스텀 데이터셋으로 합친다!!!!

class MyDataset(Dataset):
    def __init__(self, x, y):
        super().__init__()
        self.x = x
        self.y = y
        # self.x = torch.tensor(x, dtype=torch.float32).reshape(-1,1,28,28)
        # self.y = torch.tensor(y, dtype=torch.long)
    
    def __len__(self):  # 필요함, 파이썬 안에 제공되는 함수
        # 전체 데이터 개수 반환
        return len(self.x)

    def __getitem__(self, index): # 필요함
        return self.x[index], self.y[index] # 개별 샘플 반환

train_set = MyDataset(x_train, y_train)
test_set = MyDataset(x_test, y_test)


#0002. 배치 적용
train_loader = DataLoader(train_set, batch_size = 32, shuffle = True,)
test_loader = DataLoader(test_set, batch_size = 32, shuffle = False,)

#### 확인
for xb, yb in train_loader:
    print(xb.shape, xb.dtype)
    print(yb.size(), yb.dtype)
    break




# exit()
#2. 모델
class CNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(CNN, self).__init__()

        # model.add(Conv2D(64, (3,3), input_shape = (56, 56, 1)))
        self.hidden_layer1 = nn.Sequential(
            nn.Conv2d(num_features, 64, kernel_size = (3,3), stride = 1),
            # (b, 1, 56, 56) - > (b, 64, 54, 54)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2), stride = 2),    # (b, 64 , 27, 27)
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size = (3, 3), stride = 1),
            # (b, 64, 27, 27)  -> (b, 32, 25, 25)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2)),   # (b, 32, 12, 12)   # stride default = 2
            nn.Dropout(p= 0.2)

        )
        self.hidden_layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size = (3, 3), stride = 1),  # (b, 32, 12, 12)   -> (b, 16, 10, 10)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2,2)),     # (n, 16, 5, 5)
            nn.Dropout(p= 0.2)

        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16*1*1, 32),     # (16, 32)
            nn.ReLU(),
            nn.Dropout(p= 0.2)

        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU()
        )
        self.output_layer = nn.Linear(16, 10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = x.view(x.shape[0], -1)   # 플래튼
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = CNN(1).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 1e-4)  # 0.0001

def train(model, criterion, optimizer, loader):
    model.train()
    epoch_loss = 0
    epoch_acc = 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()

        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        loss.backward()
        optimizer.step()

        y_predict = torch.argmax(hypothesis, 1)   # crossentropy (softmax)
        acc = (y_predict == y_batch).float().mean()

        epoch_loss += loss.item()
        epoch_acc += acc

    return epoch_loss / len(loader), epoch_acc / len(loader)

def evaluate(model, criterion, loader):
    model.eval()  # dropout, batchnorm 빠짐
    epoch_loss = 0
    epoch_acc = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
                x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

                hypothesis = model(x_batch)
                loss = criterion(hypothesis, y_batch)

                y_predict = torch.argmax(hypothesis, 1)   # crossentropy (softmax)
                acc = (y_predict == y_batch).float().mean()

                epoch_loss += loss.item()
                epoch_acc += acc

    return epoch_loss / len(loader), epoch_acc / len(loader)

EPOCH = 10
for epoch in range(1, EPOCH+1):
    loss, acc = train(model, criterion, optimizer, train_loader)   #  model.train() 켜줘야함 
    val_loss, val_acc = evaluate(model, criterion, test_loader)
    print(f'epoch: {epoch}, loss: {loss:.4f}, acc:{ acc:.3f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.3f}')


#4. 평가, 예측
loss, acc = evaluate(model, criterion, test_loader)
print("==========================================")
print("최종 Loss :", loss)
print("최종 Acc :", acc)

        


