# 22-3 카피
from torch.utils.data import Dataset, DataLoader
import torch

x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
y = [0, 1, 0, 1, 0]

#1. 커스텀 데이터셋 맹글기
class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        # self.y = torch.tensor(y, dtype=torch.long)    # 다중분류
        self.y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
        # 이진분류

    def __len__(self):  # 필요함, 파이썬 안에 제공되는 함수
        # 전체 데이터 개수 반환
        return len(self.x)

    def __getitem__(self, index): # 필요함
        return self.x[index], self.y[index] # 개별 샘플 반환
        # return torch.tensor(self.x[index]), torch.tensor(self.y[index])

#2. 인스턴스 생성
dataset = MyDataset(x, y)

#3. DataLoader에 쏙~
loader = DataLoader(dataset, batch_size=2, shuffle=True)

#4. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print("==== 배치 :", batch_idx, "================")
    print("x :", xb)
    print("y :", yb)

print("==================================================")
print(dataset[2])
print(dataset.__getitem__(2))
print(len(dataset))
print(dataset.__len__())