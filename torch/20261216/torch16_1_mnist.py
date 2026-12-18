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
path = './_data/torch/'
train_dataset = MNIST(path, train = True, download = True)
test_dataset = MNIST(path, train = False, download = True)

print(train_dataset)
print(type(train_dataset))  # <class 'torchvision.datasets.mnist.MNIST'>
print(train_dataset[59999])     # (<PIL.Image.Image image mode=L size=28x28 at 0x7BD5E3C0B010>, 5)

image, label = train_dataset[59999]
print(image)  # <PIL.Image.Image image mode=L size=28x28 at 0x79FCB9F02050>
print(label)  # 8
print(np.array(image))
print(np.array(image).shape)  # (28, 28)

x_train, y_train = train_dataset.data/255., train_dataset.targets
x_test, y_test = test_dataset.data/255., test_dataset.targets

# print(x_train)
# print(y_train)

print(x_train.shape, y_train.shape)    # torch.Size([60000, 28, 28]) torch.Size([60000])
print(np.min(x_train.numpy()), np.max(x_train.numpy()))   # 0.0 1.0

########## reshape (28, 28) -> (784,) ###########
x_train = x_train.reshape(-1,784)
x_test = x_test.view(-1, 784)
print(x_train.shape) # torch.Size([10000, 784]
print(x_test.shape)  # torch.Size([10000, 784]


#0001. xy 합친다.
train_dset = TensorDataset(x_train, y_train)
test_dset = TensorDataset(x_test, y_test)


#0002. 배치 적용
train_loader = DataLoader(train_dset, batch_size = 32, shuffle = True,)
test_loader = DataLoader(test_dset, batch_size = 32, shuffle = False,)


#2. 모델
class DNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(DNN, self).__init__()

        self.hidden_layer1 = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU()
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU()
        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.output_layer = nn.Linear(32, 10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = DNN(784).to(DEVICE)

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

        


