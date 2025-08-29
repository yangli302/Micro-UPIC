import pickle
import os
import torch
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

if __name__ == "__main__":
    file_path = 'data/twitter/friendembdding.pickle'
    if os.path.exists(file_path):
        try:
            with open(file_path, 'rb') as handle:
                data = pickle.load(handle)
                print("数据读取成功:", data)
        except Exception as e:
            print("读取数据时出错:", e)
    else:
        print("文件不存在:", file_path)
    data_numpy = data.detach().cpu().numpy()
    kmeans = KMeans(n_clusters=50, random_state=0)
    kmeans.fit(data_numpy)
    # print("聚类的中心")
    cluster_result = kmeans.cluster_centers_
    # print(cluster_result)
    labels = kmeans.predict(data_numpy)
    result = []
    for item in labels:
        result.append(cluster_result[item])

    result = torch.tensor(result)
    with open('data/twitter/cluster50.pickle', 'wb') as f:
        pickle.dump(result, f)

    print("处理完成")





