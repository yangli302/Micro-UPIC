import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from readTime.userTims import readpickle, countcCasTime


class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(64, 128)
        self.dropout1 = nn.Dropout(0.5)  # dropout layer
        self.fc2 = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(0.5)  # dropout layer
        self.fc3 = nn.Linear(64, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)  # apply dropout
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)  # apply dropout
        x = self.fc3(x)
        return x

def train_test(input_vector,output_vector,input_test_vector,output__test_vector):
    # 实例化模型、损失函数和优化器
    model = MLP()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(next(model.parameters()).is_cuda)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 训练模型
    num_epochs = 90
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        outputs = model(input_vector)
        loss = criterion(outputs.view(-1), output_vector.float())
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')

    #测试模型
    predicted_outputs = model(input_test_vector)
    print("预测次数为")
    print(predicted_outputs)
    print("真实次数为")
    print(output__test_vector)
    loss_test = criterion(predicted_outputs.view(-1), output__test_vector.float())
    print("损失值为：")
    print(loss_test)


if __name__ == "__main__":
    #读取用户嵌入向量（用户，嵌入维度）
    data = readpickle("D://论文//微观预测//test-MSHGANT//data//christianity//userembdding.pickle")
    print(data)
    #获取用户参与级联次数的数据，是一个列表里面存放着对应用户参与级联的次数
    times = countcCasTime("christianity")
    times = torch.tensor(times)
    #截取2到n行
    # subset_tensor = tensor[1:n, :]
    #从第n行到第六行
    # vector[n:]
    train_test(data[1:1600,:].to('cuda'),times[1:1600].to('cuda'),data[1601:,:].to('cuda'),times[1601:].to('cuda'))
