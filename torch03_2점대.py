# Pytorch 2.0부터 사용 가능

import torch
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'

torch.set_default_device(device)

#1. 데이터
x = torch.tensor([[1.], [2.], [3.]])
y = torch.tensor([[2.], [4.], [6.]])

#2. 모델
model = nn.Linear(1, 1)     # y = wx + b

hypothesis = model(x)

print(x.device)
print(y.device)
print(hypothesis.device)