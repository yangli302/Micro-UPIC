# import numpy as np
# import torch
# from scipy.sparse.csgraph import floyd_warshall
#
# def generate_graph_data(adjacency_matrix, n_graph=1, n_node=5, multi_hop_max_dist=2, spatial_pos_max=3, n_edge_features=1):
#     # adjacency_matrix = np.random.randint(0, 2, size=(n_node, n_node))
#     # np.fill_diagonal(adjacency_matrix, 0)
#
#
#     adjacency_tensor = torch.tensor(adjacency_matrix, dtype=torch.float32)
#
#     # 1. Compute shortest paths using the Floyd-Warshall algorithm (via SciPy).
#     n = adjacency_matrix.shape[0]
#
#     dist = np.full((n, n), np.inf)
#     path = [[None for _ in range(n)] for _ in range(n)]
#
#     for i in range(n):
#         for j in range(n):
#             if adjacency_matrix[i][j] == 1:
#                 dist[i][j] = 1
#                 path[i][j] = [i, j]
#             if i == j:
#                 dist[i][j] = 0
#     for k in range(n):
#         for i in range(n):
#             for j in range(n):
#                 if dist[i][j] > dist[i][k] + dist[k][j]:
#                     dist[i][j] = dist[i][k] + dist[k][j]
#                     path[i][j] = path[i][k][:-1] + path[k][j]
#
#     spatial_pos = torch.tensor(dist, dtype=torch.float32).unsqueeze(0)

#     # 2. Compute attn_bias
#     attn_bias = torch.full((n_graph, n_node + 1, n_node + 1), float('inf'))
#     for i in range(n_node):
#         for j in range(n_node):
#             if spatial_pos[0][i][j] <= spatial_pos_max:
#                 attn_bias[0][i][j] = 0
#     attn_bias[0][:, -1] = attn_bias[0][-1, :] = float('inf')  # Append rows and columns
#
#
#
#     # 3. Compute in-degree
#     in_degree = torch.sum(adjacency_tensor, dim=0).unsqueeze(0)  # Compute the in-degree and expand the graph’s dimension accordingly.
#
#
#     # 4. Compute edge_input
#     edge_embedding = torch.nn.Embedding(n_node * n_node, n_edge_features)
#     edge_input = torch.zeros((n_graph, n_node, n_node, multi_hop_max_dist, n_edge_features))
#
#     for j in range(n_node):
#         for k in range(n_node):
#             if dist[j][k] == :  # When there is a direct path between the two nodes.
#                 edge_feature = edge_embedding(torch.tensor(j * n_node + k))  # Edge feature embedding
#                 edge_input[0][j][k][0] = edge_feature  # The first hop corresponds to direct edge features.
#
#                 # If multi-hop is allowed, store it in the corresponding hop container.
#                 for hop in range(1, multi_hop_max_dist):
#                     for m in range(n_node):
#                         if adjacency_tensor[k][m] == 1:  # There is an edge from k to m.
#                             edge_input[0][j][m][hop] = edge_embedding(torch.tensor(k * n_node + m))
#
#
#
#     # 5. Computation of attn_edge_type
#     attn_edge_type = torch.zeros((n_graph, n_node, n_node, n_edge_features))
#
#     for j in range(n_node):
#         for k in range(n_node):
#             if adjacency_tensor[j][k] == 1:  # Only when an edge exists
#                 attn_edge_type[0][j][k] = edge_embedding(torch.tensor(j * n_node + k))  # Edge feature embedding
#
#
#
#     return {
#         "adjacency_matrix": adjacency_matrix,
#         "spatial_pos": spatial_pos,
#         "attn_bias": attn_bias,
#         "in_degree": in_degree,
#         "edge_input": edge_input,
#         "attn_edge_type": attn_edge_type
#     }