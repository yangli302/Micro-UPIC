import pickle

import numpy as np

from dataLoader import Options
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

import matplotlib.pyplot as plt

def countcCasTime(data_name):
    count = {}

    with open("D://论文//微观预测//test-MSHGANT//data//"+data_name+"//cascades.txt", "r", encoding='utf-8') as f:
        for line in f:
            chunks = line.strip().split(',')
            for chunk in chunks:
                if len(chunk.split()) == 3:
                    user = chunk.split()[1]
                elif len(chunk.split()) == 2:
                    user = chunk.split()[0]
                if user in count:
                    count[user] += 1
                else:
                    count[user] = 1

    #读取用户字典，查找用户在字典中所处的位置，将用户参与级联的次数写到相应的位置上去
    with open("D://论文//微观预测//test-MSHGANT//data//"+data_name+"//u2idx.pickle", 'rb') as f:
        data = pickle.load(f) #data是一个字典（userid,下标）

    times = [0] * len(data)
    for user, t in count.items():
        # print(data[user])
        times[data[user]] = t

    #将用户参加级联的次数写入到文件count.pickle中，方便下次使用
    # with open(options.count, 'wb') as handle:
    #     pickle.dump(count, handle, protocol=pickle.HIGHEST_PROTOCOL)
    # print(len(times))
    # print(times)
    return times
#读取pickle文件，返回文件里的值
def readpickle(data_name):
    with open(data_name, 'rb') as f:
        data = pickle.load(f)
    # print(data)
    # print(data.shape)
    return data

# 传入的参数分别是用户的嵌入特征，分类的个数，用户参加级联的次数
def cluster(features,num_clusters,times):

    #print(labels.shape)

    # 初始化 t-SNE 模型
    tsne = TSNE(n_components=2, random_state=0)
    # 使用 t-SNE 进行降维
    X_tsne = tsne.fit_transform(features)

    # 创建 KMeans 模型
    kmeans = KMeans(n_clusters=num_clusters, max_iter=5000)
    # 拟合模型
    kmeans.fit(features)
    # 获取聚类结果
    labels = kmeans.labels_

    # 绘制聚类结果
    plt.figure(figsize=(8, 6))
    times = np.array(times)
    # 绘制每个类别的数据点
    for cluster_label in range(num_clusters):
        cluster_points = features[labels == cluster_label]
        # times[labels == cluster_label]
        print("分出的类别为：",cluster_label+1)
        # print(times[labels == cluster_label])
        print("该类别中用户参与级联的总次数为：",sum(times[labels == cluster_label]))
        print("该类别中用户参与级联的平局次数为：",sum(times[labels == cluster_label])/len(times[labels == cluster_label]))
        print("该类别中用户参与级联的次数的方差为：",np.var(times[labels == cluster_label]))
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Cluster {cluster_label + 1}')

    # 绘制聚类中心点
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], marker='*', s=200, color='black',
                label='Centroids')

    plt.title('KMeans Clustering')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    #plt.grid(True)
    plt.show()

#绘制用户相关热力图
def userheatmap(features):
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt



    df = pd.DataFrame(features)

    # 计算相关性矩阵
    corr_matrix = df.corr()

    # 绘制热力图
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
    plt.title('用户相关性热力图')
    plt.show()
#绘制用户参加级联次数的柱状图
def userTimesTu(data):
    import matplotlib.pyplot as plt

    plt.rcParams['font.sans-serif'] = [u'SimHei']  # 中文字体可修改
    plt.rcParams['axes.unicode_minus'] = False

    # 横坐标是用户的序号从0开始
    x = list(range(len(data)))
    # 纵坐标是用户参加级联次数
    y = data
    plt.bar(x, y)
    plt.xlabel('用户序号')
    plt.ylabel('参加级联次数')
    plt.title('用户参加级联次数柱状图')
    plt.show()

if __name__ == "__main__":
    #验证是否收集到了用户的嵌入
    # readpickle("D://论文//微观预测//test-MSHGANT//data//christianity//userembdding.pickle")
    data = readpickle("D://论文//微观预测//test-MSHGANT//data//christianity//userembdding.pickle")
    # 记录数据集中用户参与级联的次数
    #times = countcCasTime("christianity")
    #聚类成为两类
    #cluster(data.detach().cpu().numpy(), 2,times)

    # 用户之间关系的热力图
    userheatmap(data.detach().cpu().numpy())

    #data = countcCasTime("christianity")
    #data.sort(reverse=True)
    #userTimesTu(data)



