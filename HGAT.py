
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from layer import HGATLayer
from torch_geometric.nn import GCNConv
import torch.nn.init as init
import Constants
from TransformerBlock import TransformerBlock
from torch.autograd import Variable
from torch.nn import Transformer
import pickle
from nodeformer import *


class TimeEncoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(TimeEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),  # Input dimension is input_dim, output dimension is 256
            nn.ReLU(),
            nn.Linear(256, output_dim),  # Output dimension is output_dim, set to 8 here
            nn.BatchNorm1d(output_dim)  # Adding BatchNorm1d after the final linear layer
        )

    def forward(self, x):
        # Ensure input tensor x has the same dtype as the weight tensor of the linear layers
        x = x.to(self.encoder[0].weight.dtype)  # Convert x to the same dtype as the weight of the first Linear layer
        encoded = self.encoder(x)
        return encoded


def get_previous_user_mask(seq, user_size):
    ''' Mask previous activated users.'''
    assert seq.dim() == 2
    prev_shape = (seq.size(0), seq.size(1), seq.size(1))
    seqs = seq.repeat(1, 1, seq.size(1)).view(seq.size(0), seq.size(1), seq.size(1))
    previous_mask = np.tril(np.ones(prev_shape)).astype('float32')
    previous_mask = torch.from_numpy(previous_mask)
    if seq.is_cuda:
        previous_mask = previous_mask.cuda()
    masked_seq = previous_mask * seqs.data.float()

    # force the 0th dimension (PAD) to be masked
    PAD_tmp = torch.zeros(seq.size(0), seq.size(1), 1)
    if seq.is_cuda:
        PAD_tmp = PAD_tmp.cuda()
    masked_seq = torch.cat([masked_seq, PAD_tmp], dim=2)
    ans_tmp = torch.zeros(seq.size(0), seq.size(1), user_size)
    if seq.is_cuda:
        ans_tmp = ans_tmp.cuda()
    masked_seq = ans_tmp.scatter_(2, masked_seq.long(), float(-1000))
    masked_seq = Variable(masked_seq, requires_grad=False)
    # print("masked_seq ",masked_seq.size())
    return masked_seq.cuda()


# Fusion gate
class Fusion(nn.Module):
    def __init__(self, input_size, out=1, dropout=0.2):
        super(Fusion, self).__init__()
        self.linear1 = nn.Linear(input_size, input_size)
        self.linear2 = nn.Linear(input_size, out)
        self.dropout = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        init.xavier_normal_(self.linear1.weight)
        init.xavier_normal_(self.linear2.weight)

    def forward(self, hidden, dy_emb):
        emb = torch.cat([hidden.unsqueeze(dim=0), dy_emb.unsqueeze(dim=0)], dim=0)
        emb_score = F.softmax(self.linear2(torch.tanh(self.linear1(emb))), dim=0)
        emb_score = self.dropout(emb_score)
        out = torch.sum(emb_score * emb, dim=0)
        return out

class Fusions(nn.Module):
    def __init__(self, input_size, out=1, dropout=0.2):
        super(Fusions, self).__init__()
        self.linear1 = nn.Linear(input_size, input_size)
        self.linear2 = nn.Linear(input_size, out)
        self.dropout = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        init.xavier_normal_(self.linear1.weight)
        init.xavier_normal_(self.linear2.weight)

    def forward(self, *inputs):
        emb = torch.cat([input.unsqueeze(dim=0) for input in inputs], dim=0)
        emb_score = F.softmax(self.linear2(torch.tanh(self.linear1(emb))), dim=0)
        emb_score = self.dropout(emb_score)
        out = torch.sum(emb_score * emb, dim=0)
        return out
'''Learn friendship network'''


class GraphNN(nn.Module):
    def __init__(self, ntoken, ninp, dropout=0.5, is_norm=True):
        super(GraphNN, self).__init__()
        self.embedding = nn.Embedding(ntoken, ninp, padding_idx=0)
        # in:inp,out:nip*2
        self.gnn1 = GCNConv(ninp, ninp * 2)
        self.gnn2 = GCNConv(ninp * 2, ninp)
        self.is_norm = is_norm

        self.dropout = nn.Dropout(dropout)
        if self.is_norm:
            self.batch_norm = torch.nn.BatchNorm1d(ninp)
        self.init_weights()

    def init_weights(self):
        init.xavier_normal_(self.embedding.weight)

    def forward(self, graph):
        graph_edge_index = graph.edge_index.cuda()
        graph_x_embeddings = self.gnn1(self.embedding.weight, graph_edge_index)
        graph_x_embeddings = self.dropout(graph_x_embeddings)
        graph_output = self.gnn2(graph_x_embeddings, graph_edge_index)
        if self.is_norm:
            graph_output = self.batch_norm(graph_output)
        return graph_output.cuda()

#Use NodeFormer to represent/embed users.
class nodeformerNN(nn.Module):
    def __init__(self, ntoken, ninp, dropout=0.5, is_norm=True):
        super(nodeformerNN, self).__init__()
        self.embedding = nn.Embedding(ntoken, ninp, padding_idx=0)
        # in:inp,out:nip*2
        self.nodeformer = NodeFormer(in_channels = ninp, hidden_channels = ninp, out_channels = ninp,use_edge_loss = False)
        self.is_norm = is_norm
        self.ntoken = ntoken

        self.dropout = nn.Dropout(dropout)
        if self.is_norm:
            self.batch_norm = torch.nn.BatchNorm1d(ninp)
        self.init_weights()

    def init_weights(self):
        init.xavier_normal_(self.embedding.weight)

    def forward(self, graph):
        graph_edge_index = graph.edge_index.cuda()
        adjs = proce_index(graph_edge_index,self.ntoken) #process edge information

        reshaped_features = self.embedding.weight.unsqueeze(0).unsqueeze(2) #process node information

        graph_output = self.nodeformer(reshaped_features, adjs)
        if self.is_norm:
            graph_output = self.batch_norm(graph_output)
        return graph_output.cuda()


'''Learn diffusion network'''


class HGNN_ATT(nn.Module):
    def __init__(self, input_size, n_hid, output_size, dropout=0.3, is_norm=True):
        super(HGNN_ATT, self).__init__()
        self.dropout = dropout
        self.is_norm = is_norm
        if self.is_norm:
            self.batch_norm1 = torch.nn.BatchNorm1d(output_size)
        self.gat1 = HGATLayer(input_size, output_size, dropout=self.dropout, transfer=False, concat=True, edge=True)
        self.fus1 = Fusion(output_size)

    def forward(self, x, hypergraph_list):
        root_emb = F.embedding(hypergraph_list[1].cuda(), x)

        hypergraph_list = hypergraph_list[0]
        embedding_list = {}
        for sub_key in hypergraph_list.keys():
            sub_graph = hypergraph_list[sub_key]
            sub_node_embed, sub_edge_embed = self.gat1(x, sub_graph.cuda(), root_emb)
            sub_node_embed = F.dropout(sub_node_embed, self.dropout, training=self.training)

            if self.is_norm:
                sub_node_embed = self.batch_norm1(sub_node_embed)
                sub_edge_embed = self.batch_norm1(sub_edge_embed)

            x = self.fus1(x, sub_node_embed)
            embedding_list[sub_key] = [x.cpu(), sub_edge_embed.cpu()]


        return embedding_list


class MicroUPIC(nn.Module):
    def __init__(self, opt, dropout=0.3):
        super(MicroUPIC, self).__init__()
        self.hidden_size = opt.d_word_vec

        #Record the name of the current dataset for easy concatenation of the save path below.
        self.data_name = opt.data_name

        self.n_node = opt.user_size
        self.pos_dim = 8
        self.dropout = nn.Dropout(dropout)
        self.initial_feature = opt.initialFeatureSize

# Define a temporal encoding module, where 1 indicates that each timestamp is encoded, and self.pos_dim refers to the dimension of the embedding.
        # self.timeencoder = TimeEncoder(1, self.pos_dim)

        self.hgnn = HGNN_ATT(self.initial_feature, self.hidden_size * 2, self.hidden_size, dropout=dropout)
        self.hgnn1 = HGNN_ATT(self.initial_feature, self.hidden_size * 2, self.hidden_size, dropout=dropout)
        self.hgnn2 = HGNN_ATT(self.initial_feature, self.hidden_size * 2, self.hidden_size, dropout=dropout)
        
        self.gnn = GraphNN(self.n_node, self.initial_feature, dropout=dropout)
        self.cas_gnn = GraphNN(self.n_node, self.initial_feature, dropout=dropout)
        self.fus = Fusion((self.hidden_size + self.pos_dim     ) * 2)
        self.fus2 = Fusion(self.hidden_size)

        self.fusQ = Fusion(self.hidden_size)
        self.fusK = Fusion(self.hidden_size)
        self.myfus = Fusions(self.hidden_size)


        self.pos_embedding = nn.Embedding(1000, self.pos_dim)
        #ecoder_attention1
        self.ecoder_attention1 = TransformerBlock(input_size=self.hidden_size + self.pos_dim    , n_heads=8)
        self.encoder_att_comm1 = TransformerBlock(input_size=self.hidden_size + self.pos_dim    , n_heads=8)

        self.ecoder_attention2 = TransformerBlock(input_size=self.hidden_size + self.pos_dim    , n_heads=8)
        self.encoder_att_comm2 = TransformerBlock(input_size=self.hidden_size + self.pos_dim    , n_heads=8)


        self.linear2 = nn.Linear((self.hidden_size + self.pos_dim    ) * 2, self.n_node)
        self.embedding = nn.Embedding(self.n_node, self.initial_feature, padding_idx=0)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def selectnomask(self, user_embeddings, mask):
        assert user_embeddings.dim() == 3, "Embeddings should be a 3D tensor"
        assert mask.dim() == 2, "Mask should be a 2D tensor"
        assert user_embeddings.size(0) == mask.size(0), "Batch size must match"
        assert user_embeddings.size(1) == mask.size(1), "Length must match"
        filtered_embeddings = user_embeddings[~mask]  # Expand the mask along the last dimension.
        return filtered_embeddings



    def forward(self, input, input_timestamp, input_idx, graph,cascade_graph, hypergraph_list_4,hypergraph_list_8,hypergraph_list_16, cluster_data):

        input = input[:, :-1]
        input_timestamp = input_timestamp[:, :-1]
        hidden = self.dropout(self.gnn(graph))
        #Fusion of forwarding information and following information
        cas_hidden = self.dropout(self.cas_gnn(cascade_graph))
        hidden = self.fus2(hidden, cas_hidden)
        
        memory_emb_list = self.hgnn(hidden, hypergraph_list_8)

        memory_emb_list_4 = self.hgnn1(hidden,hypergraph_list_4)
        memory_emb_list_16 = self.hgnn2(hidden,hypergraph_list_16)

        # if is_loda_embedding:
        #     Collect the user's social embeddings and user followee relationship embeddings, and record them in a file.
        #     with open('data/'+self.data_name+'/friendembdding.pickle', 'wb') as handle:
        #         pickle.dump(hidden, handle, protocol=pickle.HIGHEST_PROTOCOL)


        #     Collect the historical cascade embedding of the user in the last time period and record it in a file.
        #     with open('data/'+self.data_name+'/hiscasembdding.pickle', 'wb') as handle:
        #         pickle.dump(memory_emb_list[list(memory_emb_list.keys())[-1]][0], handle, protocol=pickle.HIGHEST_PROTOCOL)


        #     Collect the fusion version of user social embeddings and user relationship embeddings, and then perform clustering on this embedding.
        #     user_embedding  = self.myfus(hidden.cuda(), memory_emb_list[list(memory_emb_list.keys())[-1]][0].cuda())
        #     with open('data/'+self.data_name+'/userembdding.pickle', 'wb') as handle:
        #         pickle.dump(user_embedding, handle, protocol=pickle.HIGHEST_PROTOCOL)

        mask = (input == Constants.PAD)

        false_count = (~mask).sum().item()
        print(false_count)



        batch_t = torch.arange(input.size(1)).expand(input.size()).cuda()
        order_embed = self.dropout(self.pos_embedding(batch_t))
        batch_size, max_len = input.size()

        zero_vec = torch.zeros_like(input)
        dyemb = torch.zeros(batch_size, max_len, self.hidden_size).cuda()
        cas_emb = torch.zeros(batch_size, max_len, self.hidden_size).cuda()

        for ind, time in enumerate(sorted(memory_emb_list.keys())):
            if ind == 0:
                sub_input = torch.where(input_timestamp <= time, input, zero_vec)
                sub_emb = F.embedding(sub_input.cuda(), hidden.cuda())
                temp = sub_input == 0
                sub_cas = sub_emb.clone()
            else:
                cur = torch.where(input_timestamp <= time, input, zero_vec) - sub_input
                temp = cur == 0

                sub_cas = torch.zeros_like(cur)
                sub_cas[~temp] = 1
                sub_cas = torch.einsum('ij,i->ij', sub_cas, input_idx)
                sub_cas = F.embedding(sub_cas.cuda(), list(memory_emb_list.values())[ind - 1][1].cuda())
                sub_emb = F.embedding(cur.cuda(), list(memory_emb_list.values())[ind - 1][0].cuda())
                sub_input = cur + sub_input

            sub_cas[temp] = 0
            sub_emb[temp] = 0
            dyemb += sub_emb
            cas_emb += sub_cas

            if ind == len(memory_emb_list) - 1:
                sub_input = input - sub_input
                temp = sub_input == 0

                sub_cas = torch.zeros_like(sub_input)
                sub_cas[~temp] = 1
                sub_cas = torch.einsum('ij,i->ij', sub_cas, input_idx)
                sub_cas = F.embedding(sub_cas.cuda(), list(memory_emb_list.values())[ind - 1][1].cuda())
                sub_cas[temp] = 0
                sub_emb = F.embedding(sub_input.cuda(), list(memory_emb_list.values())[ind][0].cuda())
                sub_emb[temp] = 0

                dyemb += sub_emb
                cas_emb += sub_cas
        # dyemb = self.fus2(dyemb,cas_emb)



        dyemb_4 = torch.zeros(batch_size, max_len, self.hidden_size).cuda()
        cas_emb_4 = torch.zeros(batch_size, max_len, self.hidden_size).cuda()

        for ind, time in enumerate(sorted(memory_emb_list_4.keys())):
            if ind == 0:
                sub_input = torch.where(input_timestamp <= time, input, zero_vec)
                sub_emb = F.embedding(sub_input.cuda(), hidden.cuda())
                temp = sub_input == 0
                sub_cas = sub_emb.clone()
            else:
                cur = torch.where(input_timestamp <= time, input, zero_vec) - sub_input
                temp = cur == 0

                sub_cas = torch.zeros_like(cur)
                sub_cas[~temp] = 1
                sub_cas = torch.einsum('ij,i->ij', sub_cas, input_idx)
                sub_cas = F.embedding(sub_cas.cuda(), list(memory_emb_list_4.values())[ind - 1][1].cuda())
                sub_emb = F.embedding(cur.cuda(), list(memory_emb_list_4.values())[ind - 1][0].cuda())
                sub_input = cur + sub_input

            sub_cas[temp] = 0
            sub_emb[temp] = 0
            dyemb_4 += sub_emb
            cas_emb_4 += sub_cas

            if ind == len(memory_emb_list_4) - 1:
                sub_input = input - sub_input
                temp = sub_input == 0

                sub_cas = torch.zeros_like(sub_input)
                sub_cas[~temp] = 1
                sub_cas = torch.einsum('ij,i->ij', sub_cas, input_idx)
                sub_cas = F.embedding(sub_cas.cuda(), list(memory_emb_list_4.values())[ind - 1][1].cuda())
                sub_cas[temp] = 0
                sub_emb = F.embedding(sub_input.cuda(), list(memory_emb_list_4.values())[ind][0].cuda())
                sub_emb[temp] = 0

                dyemb_4 += sub_emb
                cas_emb_4 += sub_cas
        # dyemb = self.fus2(dyemb,cas_emb)


        dyemb_16 = torch.zeros(batch_size, max_len, self.hidden_size).cuda()
        cas_emb_16 = torch.zeros(batch_size, max_len, self.hidden_size).cuda()

        for ind, time in enumerate(sorted(memory_emb_list_16.keys())):
            if ind == 0:
                sub_input = torch.where(input_timestamp <= time, input, zero_vec)
                sub_emb = F.embedding(sub_input.cuda(), hidden.cuda())
                temp = sub_input == 0
                sub_cas = sub_emb.clone()
            else:
                cur = torch.where(input_timestamp <= time, input, zero_vec) - sub_input
                temp = cur == 0

                sub_cas = torch.zeros_like(cur)
                sub_cas[~temp] = 1
                sub_cas = torch.einsum('ij,i->ij', sub_cas, input_idx)
                sub_cas = F.embedding(sub_cas.cuda(), list(memory_emb_list_16.values())[ind - 1][1].cuda())
                sub_emb = F.embedding(cur.cuda(), list(memory_emb_list_16.values())[ind - 1][0].cuda())
                sub_input = cur + sub_input

            sub_cas[temp] = 0
            sub_emb[temp] = 0
            dyemb_16 += sub_emb
            cas_emb_16 += sub_cas

            if ind == len(memory_emb_list_16) - 1:
                sub_input = input - sub_input
                temp = sub_input == 0

                sub_cas = torch.zeros_like(sub_input)
                sub_cas[~temp] = 1
                sub_cas = torch.einsum('ij,i->ij', sub_cas, input_idx)
                sub_cas = F.embedding(sub_cas.cuda(), list(memory_emb_list_16.values())[ind - 1][1].cuda())
                sub_cas[temp] = 0
                sub_emb = F.embedding(sub_input.cuda(), list(memory_emb_list_16.values())[ind][0].cuda())
                sub_emb[temp] = 0

                dyemb_16 += sub_emb
                cas_emb_16 += sub_cas
        # dyemb = self.fus2(dyemb,cas_emb)



        dyemb = self.myfus(dyemb_4,dyemb,dyemb_16)
        #Concatenate community information with user representations, where the community information is concatenated into a 64-bit representation.
        
        cluster_data = F.embedding(input.cuda(), cluster_data.cuda())
        fri_embed = F.embedding(input.cuda(), hidden.cuda())

        #Fuse it with Q and K.
        fri_embedQK = torch.cat([self.fusQ(cluster_data, fri_embed), order_embed], dim=-1).cuda()
        diff_embedQK =  torch.cat([self.fusK(cluster_data, dyemb), order_embed], dim=-1).cuda()


        
        diff_embed = torch.cat([dyemb , order_embed], dim=-1).cuda()
        fri_embed = torch.cat([fri_embed , order_embed], dim=-1).cuda()

        diff_att_out = self.ecoder_attention1(diff_embedQK.cuda(), diff_embedQK.cuda(), diff_embed.cuda(),mask=mask.cuda())
        diff_att_out1 = self.encoder_att_comm1(diff_embedQK.cuda(), diff_embedQK.cuda(), diff_embed.cuda(),mask=mask.cuda())

        diff_att_out = self.dropout(diff_att_out.cuda())

        fri_att_out = self.ecoder_attention2(fri_embedQK.cuda(), fri_embedQK.cuda(), fri_embed.cuda(), mask=mask.cuda())
        fri_att_out1 = self.encoder_att_comm2(fri_embedQK.cuda(), fri_embedQK.cuda(), fri_embed.cuda(),
                                               mask=mask.cuda())
        fri_att_out = self.dropout(fri_att_out.cuda())
        diff_att_out2 = torch.cat([diff_att_out,diff_att_out1],dim=-1).cuda()
        fri_att_out2 = torch.cat([fri_att_out,fri_att_out1],dim=-1).cuda()
        att_out = self.fus(diff_att_out2.cuda(), fri_att_out2.cuda())
        # conbine users and cascades
        output_u = self.linear2(att_out.cuda())  # (bsz, user_len, |U|)
        mask1 = get_previous_user_mask(input.cpu(), self.n_node)
        return (output_u + mask1).view(-1, output_u.size(-1)).cuda(), self.selectnomask(diff_att_out, mask), \
               self.selectnomask(fri_att_out,mask),\
               self.selectnomask(diff_att_out1,mask),\
               self.selectnomask(fri_att_out1,mask)



