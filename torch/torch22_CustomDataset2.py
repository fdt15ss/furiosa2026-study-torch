# 22-1 카피
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torch
#1. 커스텀 데이터셋 맹글기
# class MyDataset(Dataset):
#     def __init__(self):
#         self.x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
#         self.y = [0, 1, 0, 1, 0]

#     def __len__(self):  # 필요함, 파이썬 안에 제공되는 함수
#         return len(self.x)

#     def __getitem__(self, index): # 필요함
#         return self.x[index], self.y[index]

x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = torch.tensor([0, 1, 0, 1, 0])


#2. 인스턴스 생성
# dataset = MyDataset()
dataset = TensorDataset(x, y)

#3. DataLoader에 쏙~
loader = DataLoader(dataset, batch_size=2, shuffle=True)

#4. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print("==== 배치 :", batch_idx, "================")
    print("x :", xb)
    print("y :", yb)