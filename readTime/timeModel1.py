import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from readTime.timesModel import MLP
from readTime.userTims import readpickle, countcCasTime


class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(True)
        )
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(True),
            nn.Linear(64, 64)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
def train_test1(input_vector,output_vector,input_test_vector,output_test_vector):
    # Initialize Autoencoder and MLP
    autoencoder = Autoencoder()
    mlp = MLP()

    # Loss function and optimizer for MLP
    criterion_mlp = nn.MSELoss()
    optimizer_mlp = optim.Adam(mlp.parameters(), lr=0.001)

    # Loss function and optimizer for Autoencoder decoder and input reconstruction
    criterion_decoder = nn.MSELoss()
    optimizer_decoder = optim.Adam(autoencoder.decoder.parameters(), lr=0.001)

    # Training loop
    num_epochs = 70
    for epoch in range(num_epochs):
        running_loss_mlp = 0.0
        running_loss_decoder = 0.0
        # Assuming train_loader is DataLoader for X_train
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        autoencoder.encoder.to(device)
        encoded_features = autoencoder.encoder(input_vector)  # Extract features using encoder
        optimizer_mlp.zero_grad()
        optimizer_decoder.zero_grad()



        # Pass encoded features to MLP
        mlp.to(device)
        outputs_mlp = mlp(encoded_features)
        loss_mlp = criterion_mlp(outputs_mlp.view(-1), output_vector.float())  # Calculate MLP loss

        # Reconstruct input using autoencoder decoder
        autoencoder.decoder.to(device)
        reconstructed_inputs = autoencoder.decoder(encoded_features)
        loss_decoder = criterion_decoder(reconstructed_inputs, input_vector)  # Calculate decoder loss

        # Backpropagation and optimization for MLP
        loss_mlp.backward(retain_graph=True)
        optimizer_mlp.step()

        # Backpropagation and optimization for decoder
        loss_decoder.backward()
        optimizer_decoder.step()

        running_loss_mlp += loss_mlp.item()
        running_loss_decoder += loss_decoder.item()
        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch [{epoch + 1}/{num_epochs}], MLP Loss: {running_loss_mlp}, Decoder Loss: {running_loss_decoder }")

    print("Finished Training")


    #测试模型
    predicted_outputs = autoencoder.encoder(input_test_vector)
    predicted_outputs = mlp(predicted_outputs)
    print("预测次数为")
    print(predicted_outputs)
    print("真实次数为")
    print(output_test_vector)
    loss_test = criterion_mlp(predicted_outputs.view(-1), output_test_vector.float())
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
    train_test1(data[1:1600,:].to('cuda'),times[1:1600].to('cuda'),data[1601:,:].to('cuda'),times[1601:].to('cuda'))
