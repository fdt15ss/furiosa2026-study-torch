import torch

a = torch.tensor([1.,2.,3.]).cuda() # (3,) 크기의 텐서
b = torch.tensor([4.,5.,6.]).cuda()

c = a + b
print(a)
print(b)
print(c)
print(c.device)