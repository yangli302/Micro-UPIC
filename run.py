

import argparse
import time
import numpy as np
import Constants
import torch
import torch.nn as nn
from graphConstruct import ConRelationGraph, ConHyperGraphList, cashistory
from dataLoader import Split_data, DataLoader
from Metrics import Metrics
from HGAT import MicroUPIC
from Optim import ScheduledOptim
import swanlab
import pickle




torch.backends.cudnn.deterministic = True
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
np.random.seed(0)
torch.cuda.manual_seed(0)

metric = Metrics()


parser = argparse.ArgumentParser()
parser.add_argument('-data_name', default='twitter')
parser.add_argument('-epoch', type=int, default=50)
parser.add_argument('-batch_size', type=int, default=64)
parser.add_argument('-d_model', type=int, default=64)
parser.add_argument('-initialFeatureSize', type=int, default=64)
parser.add_argument('-train_rate', type=float, default=0.8)
parser.add_argument('-valid_rate', type=float, default=0.1)
parser.add_argument('-n_warmup_steps', type=int, default=1000)
parser.add_argument('-dropout', type=float, default=0.3)
parser.add_argument('-log', default=None)
parser.add_argument('-save_path', default= "./checkpoints/C1.pth")
parser.add_argument('-save_mode', type=str, choices=['all', 'best'], default='best')
parser.add_argument('-no_cuda', action='store_true')
parser.add_argument('-pos_emb', type=bool, default=True)
parser.add_argument('-cluster', default="cluster60")

opt = parser.parse_args()
opt.d_word_vec = opt.d_model
#print(opt)


def get_performance(crit, pred, gold):

    loss = crit(pred, gold.contiguous().view(-1))
    pred = pred.max(1)[1]
    gold = gold.contiguous().view(-1)
    n_correct = pred.data.eq(gold.data)
    n_correct = n_correct.masked_select(gold.ne(Constants.PAD).data).sum().float()
    return loss, n_correct

def Dis_divergence_matrix(user_features):
    random_indices = torch.randint(0, user_features.size(0), (50,))
    user_features = user_features[random_indices]
    user_features = torch.exp(user_features)
    user_features = user_features / user_features.sum(dim=1, keepdim=True)
    user_features = user_features + 1e-10
    P = user_features.unsqueeze(1)
    Q = user_features.unsqueeze(0)
    Dis_matrix = (P * (torch.log(P) - torch.log(Q))).sum(dim=2)
    total_Dis_divergence = Dis_matrix.sum()
    return total_Dis_divergence

def train_epoch(model, training_data, graph,cascade_graph, hypergraph_list_4,hypergraph_list_8,hypergraph_list_16, loss_func, optimizer,optimizer_unique,optimizer_comm,cluster_data):
    # train
    model.train()
    total_loss = 0.0
    n_total_words = 0.0
    n_total_correct = 0.0
    batch_num = 0.0
    for i, batch in enumerate(training_data): # tqdm(training_data, mininterval=2, desc='  - (Training)   ', leave=False):
        # data preparing
        tgt, tgt_timestamp, tgt_idx = (item.cuda() for item in batch)
        np.set_printoptions(threshold=np.inf)
        gold = tgt[:, 1:]
        n_words = gold.data.ne(Constants.PAD).sum().float()
        n_total_words += n_words
        batch_num += tgt.size(0)
        # training
        optimizer.zero_grad()
        # Features unique to diff_att_out and fri_att_outt; features shared between diff_att_out1 and fri_att_out1.
        pred, diff_att_out, fri_att_out, diff_att_out1, fri_att_out1= model(tgt, tgt_timestamp,tgt_idx, graph,cascade_graph, hypergraph_list_4,hypergraph_list_8,hypergraph_list_16,cluster_data)
        # Record each loss value and perform gradient updates for the dedicated module accordingly.
        loss_unique = Dis_divergence_matrix(diff_att_out) + Dis_divergence_matrix(fri_att_out)
        loss_unique = -loss_unique
        if loss_unique > -330:
            optimizer_unique.zero_grad()
            loss_unique.backward(retain_graph=True)
            optimizer_unique.step()
            optimizer_unique.update_learning_rate()
        loss_comm = Dis_divergence_matrix(diff_att_out1) + Dis_divergence_matrix(fri_att_out1)
        if loss_comm > 1.5:
            optimizer_comm.zero_grad()
            loss_comm.backward(retain_graph=True)
            optimizer_comm.step()
            optimizer_comm.update_learning_rate()
        # Once more at the output, perform a global-parameter gradient update.
        pred, diff_att_out, fri_att_out, diff_att_out1, fri_att_out1 = model(tgt, tgt_timestamp, tgt_idx, graph,cascade_graph,
                                                                             hypergraph_list_4, hypergraph_list_8,
                                                                             hypergraph_list_16, cluster_data)
        # loss
        loss, n_correct = get_performance(loss_func, pred, gold)
        optimizer.zero_grad()
        loss.backward()
        # parameter update
        optimizer.step()
        optimizer.update_learning_rate()
        n_total_correct += n_correct
        total_loss += loss.item()
    return total_loss/n_total_words, n_total_correct/n_total_words

def train_model(MicroUPIC, data_path):
    # ========= Preparing DataLoader =========#
    user_size, total_cascades, timestamps, train, valid, test = Split_data(data_path, opt.train_rate, opt.valid_rate, load_dict=True)
    train_data = DataLoader(train, batch_size=opt.batch_size, load_dict=True, cuda=False)
    valid_data = DataLoader(valid, batch_size=opt.batch_size, load_dict=True, cuda=False)
    test_data = DataLoader(test, batch_size=opt.batch_size, load_dict=True, cuda=False)
    relation_graph = ConRelationGraph(data_path)
    # Historical cascade information incorporated into the training set
    cascade_graph = cashistory(train[0])
    # The historical cascade graph is chronologically divided into three segments with intervals of 4, 8, and 16, respectively.
    hypergraph_list_8 = ConHyperGraphList(total_cascades, timestamps, user_size)
    hypergraph_list_4 = ConHyperGraphList(total_cascades,timestamps,user_size,4)
    hypergraph_list_16 = ConHyperGraphList(total_cascades, timestamps, user_size, 16)
    # Read the categories from the file.
    # print(opt.cluster)
    with open('data/'+opt.data_name+'/'+opt.cluster+'.pickle', 'rb') as handle:
        cluster_data = pickle.load(handle)
    opt.user_size = user_size
    # ========= Preparing Model =========#
    model = MicroUPIC(opt, dropout = opt.dropout)
    loss_func = nn.CrossEntropyLoss(size_average=False, ignore_index=Constants.PAD)
    params = model.parameters()
    optimizerAdam = torch.optim.Adam(params, betas=(0.9, 0.98), eps=1e-09)
    optimizer = ScheduledOptim(optimizerAdam, opt.d_model, opt.n_warmup_steps)
    # params_unique = model.parameters()
    params_unique = list(model.ecoder_attention1.parameters()) + list(model.ecoder_attention2.parameters())
    optimizerAdam_unique = torch.optim.Adam(params_unique, betas=(0.9, 0.98), eps=1e-09)
    optimizer_unique = ScheduledOptim(optimizerAdam_unique, opt.d_model, opt.n_warmup_steps)
    # params_comm = model.parameters()
    params_comm = list(model.encoder_att_comm1.parameters()) + list(model.encoder_att_comm2.parameters())
    optimizerAdam_comm = torch.optim.Adam(params_comm, betas=(0.9, 0.98), eps=1e-09)
    optimizer_comm = ScheduledOptim(optimizerAdam_comm, opt.d_model, opt.n_warmup_steps)
    if torch.cuda.is_available():
        model = model.cuda()
        loss_func = loss_func.cuda()
    validation_history = 0.0
    best_scores = {}
    for epoch_i in range(opt.epoch):
        print('\n[ Epoch', epoch_i, ']')
        start = time.time()
        train_loss, train_accu = train_epoch(model, train_data, relation_graph,cascade_graph,hypergraph_list_4, hypergraph_list_8,hypergraph_list_16, loss_func, optimizer,optimizer_unique,optimizer_comm,cluster_data)
        print('  - (Training)   loss: {loss: 8.5f}, accuracy: {accu:3.3f} %, ' \
              'elapse: {elapse:3.3f} min'.format(
            loss=train_loss, accu=100 * train_accu,
            elapse=(time.time() - start) / 60))
        swanlab.log({"loss": train_loss, "accu": 100 * train_accu})
        if epoch_i >= 0:
            start = time.time()
            scores = test_epoch(model, valid_data, relation_graph,cascade_graph, hypergraph_list_4, hypergraph_list_8,hypergraph_list_16,cluster_data)
            print('  - ( Validation )) ')
            for metric in scores.keys():
                print(metric + ' ' + str(scores[metric]))
            print("Validation use time: ", (time.time() - start) / 60, "min")
            print('  - (Test) ')
            scores = test_epoch(model, test_data, relation_graph,cascade_graph, hypergraph_list_4, hypergraph_list_8,hypergraph_list_16,cluster_data)
            for metric in scores.keys():
                print(metric + ' ' + str(scores[metric]))
                swanlab.log({metric: 100 * scores[metric]})
            if validation_history <= sum(scores.values()):
                print("Best Validation hit@100:{} at Epoch:{}".format(scores["hits@100"], epoch_i))
                validation_history = sum(scores.values())
                best_scores = scores
                print("Save best model!!!")
    print(" -(Finished!!) \n Best scores: ")
    for metric in best_scores.keys():
        print(metric + ' ' + str(best_scores[metric]))

def test_epoch(model, validation_data, graph,cascade_graph, hypergraph_list_4,hypergraph_list_8,hypergraph_list_16 ,cluster_data, k_list=[10, 50, 100]):
    ''' Epoch operation in evaluation phase '''
    model.eval()
    scores = {}
    for k in k_list:
        scores['hits@' + str(k)] = 0
        scores['map@' + str(k)] = 0
    n_total_words = 0
    with torch.no_grad():
        for i, batch in enumerate(validation_data):  #tqdm(validation_data, mininterval=2, desc='  - (Validation) ', leave=False):
            # prepare data
            tgt, tgt_timestamp, tgt_idx =  batch
            y_gold = tgt[:, 1:].contiguous().view(-1).detach().cpu().numpy()
            # forward
            pred,*_ = model(tgt, tgt_timestamp, tgt_idx, graph,cascade_graph, hypergraph_list_4,hypergraph_list_8,hypergraph_list_16 ,cluster_data)
            y_pred = pred.detach().cpu().numpy()
            scores_batch, scores_len = metric.compute_metric(y_pred, y_gold, k_list)
            n_total_words += scores_len
            for k in k_list:
                scores['hits@' + str(k)] += scores_batch['hits@' + str(k)] * scores_len
                scores['map@' + str(k)] += scores_batch['map@' + str(k)] * scores_len
    for k in k_list:
        scores['hits@' + str(k)] = scores['hits@' + str(k)] / n_total_words
        scores['map@' + str(k)] = scores['map@' + str(k)] / n_total_words
    return scores


def test_model(MicroUPIC, data_path):
    user_size, total_cascades, timestamps, train, valid, test = Split_data(data_path, opt.train_rate, opt.valid_rate, load_dict=True)
    test_data = DataLoader(test, batch_size=opt.batch_size, load_dict=True, cuda=False)
    relation_graph = ConRelationGraph(data_path)

    cascade_graph = cashistory(train[0])

    # hypergraph_list = ConHyperGraphList(train, user_size)

    hypergraph_list_8 = ConHyperGraphList(total_cascades, timestamps, user_size)
    hypergraph_list_4 = ConHyperGraphList(total_cascades,timestamps,user_size,4)
    hypergraph_list_16 = ConHyperGraphList(total_cascades, timestamps, user_size, 16)

    with open('data/'+opt.data_name+'/'+opt.cluster+'.pickle', 'rb') as handle:
        cluster_data = pickle.load(handle)

    opt.user_size = user_size
    model = MicroUPIC(opt, dropout = opt.dropout)
    model.load_state_dict(torch.load(opt.save_path))
    model.cuda()
    scores = test_epoch(model, test_data, relation_graph,cascade_graph, hypergraph_list_4, hypergraph_list_8,hypergraph_list_16,cluster_data)
    print('  - (Test) ')
    for metric in scores.keys():
        print(metric + ' ' + str(scores[metric]))


if __name__ == "__main__":
    # swanlab.init(
    #     # 设置将记录此次运行的项目信息
    #     project="nodeformer",
    #
    #     # 跟踪超参数和运行元数据
    #     config={
    #         "learning_rate": 0.02,
    #         "architecture": "mytrasformer",
    #         "dataset": "christianity",
    #         "epochs": 60
    #     }
    # )
    model = MicroUPIC
    # train_model(model, opt.data_name)
    test_model(model, opt.data_name)



