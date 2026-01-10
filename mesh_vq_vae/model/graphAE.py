"""
Adapted from https://github.com/papagina/MeshConvolution
Implements the fully convolutional mesh autoencoder.
"""

# -*- coding: utf-8 -*-


import torch
import torch.nn as nn
import numpy as np
import os
from omegaconf import OmegaConf


class FullyConvAE(nn.Module):
    def __init__(
        self, config_model, test_mode=False
    ):  # layer_info_lst= [(point_num, feature_dim)]
        super(FullyConvAE, self).__init__()

        self.test_mode = test_mode

        self.channel_lst = config_model["channel_lst"]

        self.residual_rate_lst = config_model["residual_rate_lst"]

        self.weight_num_lst = config_model["weight_num_lst"]

        self.initial_connection_fn = config_model["initial_connection_fn"]

        data = np.load(self.initial_connection_fn)
        neighbor_id_dist_lstlst = data[:, 1:]  # point_num*(1+2*neighbor_num)
        self.point_num = data.shape[0]
        self.neighbor_id_lstlst = neighbor_id_dist_lstlst.reshape(
            (self.point_num, -1, 2)
        )[
            :, :, 0
        ]  # point_num*neighbor_num
        self.neighbor_num_lst = np.array(data[:, 0])  # point_num

        self.relu = nn.ELU()

        self.batch = config_model["batch"]

        #####For Laplace computation######
        self.initial_neighbor_id_lstlst = torch.LongTensor(
            self.neighbor_id_lstlst
        ).cuda()  # point_num*max_neighbor_num
        self.initial_neighbor_num_lst = torch.FloatTensor(
            self.neighbor_num_lst
        ).cuda()  # point_num

        self.connection_folder = config_model["connection_folder"]
        self.connection_layer_fn_lst = []
        fn_lst = os.listdir(self.connection_folder)
        self.connection_layer_lst = OmegaConf.to_object(
            config_model["connection_layer_lst"]
        )
        for layer_name in self.connection_layer_lst:
            layer_name = "_" + layer_name + "."

            find_fn = False
            for fn in fn_lst:
                if (layer_name in fn) and ((".npy" in fn) or (".npz" in fn)):
                    self.connection_layer_fn_lst += [self.connection_folder + fn]
                    find_fn = True
                    break
            if find_fn == False:
                print("!!!ERROR: cannot find the connection layer fn")

        self.init_layers(self.batch)

        self.initial_max_neighbor_num = self.initial_neighbor_id_lstlst.shape[1]

    def init_layers(self, batch):
        self.layer_lst = (
            []
        )  ##[in_channel, out_channel, in_pn, out_pn, max_neighbor_num, neighbor_num_lst,neighbor_id_lstlst,conv_layer, residual_layer]

        self.layer_num = len(self.channel_lst)

        in_point_num = self.point_num
        in_channel = 3

        for l in range(self.layer_num):
            out_channel = self.channel_lst[l]
            weight_num = self.weight_num_lst[l]
            residual_rate = self.residual_rate_lst[l]

            connection_info = np.load(self.connection_layer_fn_lst[l]) # (N, 1+2*max_neighbor_num)
            # 例如([ 7, 0, 0, 2, 1, 1, 1, 3, 1, 133, 1,132, 1, 134, 1, 6890, -1, 6890, -1, 6890, -1]
            # 7 表示7个邻接顶点，0，2，1，3，133，132，134，其他无效就是6890
            # 权重dis分别是0 1 1 1 1 1 1，无效就是-1
            out_point_num = connection_info.shape[0]
            neighbor_num_lst = torch.FloatTensor(
                connection_info[:, 0].astype(float)
            ).cuda()  # out_point_num*1 每个顶点的有效邻接顶点数量
            neighbor_id_dist_lstlst = connection_info[
                :, 1:
            ]  # out_point_num*(max_neighbor_num*2) 每个顶点的邻接顶点id+dist
            neighbor_id_lstlst = neighbor_id_dist_lstlst.reshape(
                (out_point_num, -1, 2)
            )[
                :, :, 0
            ]  # out_point_num*max_neighbor_num 
            neighbor_id_lstlst = torch.LongTensor(neighbor_id_lstlst).cuda()
            max_neighbor_num = neighbor_id_lstlst.shape[1]
            avg_neighbor_num = round(neighbor_num_lst.mean().item())
            effective_w_weights_rate = neighbor_num_lst.sum() / float(
                max_neighbor_num * out_point_num
            )
            effective_w_weights_rate = round(effective_w_weights_rate.item(), 3) # 这个没有用到吧

            pc_mask = torch.ones(in_point_num + 1).cuda()
            pc_mask[in_point_num] = 0
            neighbor_mask_lst = pc_mask[ # 每个顶点有效邻接顶点1，无效为 0  [6890, 10]
                neighbor_id_lstlst
            ].contiguous()  # out_pn*max_neighbor_num neighbor is 1 otherwise 0

            zeros_batch_outpn_outchannel = torch.zeros(
                (batch, out_point_num, out_channel)
            ).cuda()

            if (residual_rate < 0) or (residual_rate > 1):
                print("Invalid residual rate", residual_rate)
            ####parameters for conv###############
            conv_layer = ""

            if residual_rate < 1:
                weights = torch.randn(weight_num, out_channel * in_channel).cuda()

                weights = nn.Parameter(weights).cuda()

                self.register_parameter("weights" + str(l), weights)

                bias = nn.Parameter(torch.zeros(out_channel).cuda())
                self.register_parameter("bias" + str(l), bias)

                w_weights = torch.randn(out_point_num, max_neighbor_num, weight_num) / (
                    avg_neighbor_num * weight_num
                )

                w_weights = nn.Parameter(w_weights.cuda())
                self.register_parameter("w_weights" + str(l), w_weights)

                conv_layer = (weights, bias, w_weights)

            ####parameters for residual###############

            ## a residual layer with out_point_num==in_point_num and residual_rate==1 is a pooling or unpooling layer

            residual_layer = ""

            if residual_rate > 0:
                p_neighbors = ""
                weight_res = ""

                if out_point_num != in_point_num:
                    p_neighbors = nn.Parameter(
                        (
                            torch.randn(out_point_num, max_neighbor_num)
                            / (avg_neighbor_num)
                        ).cuda()
                    )
                    self.register_parameter("p_neighbors" + str(l), p_neighbors)

                if out_channel != in_channel:
                    weight_res = torch.randn(out_channel, in_channel)
                    # self.normalize_weights(weight_res)
                    weight_res = weight_res / out_channel
                    weight_res = nn.Parameter(weight_res.cuda())
                    self.register_parameter("weight_res" + str(l), weight_res)

                residual_layer = (weight_res, p_neighbors)

            #####put everythin together

            layer = (
                in_channel,
                out_channel,
                in_point_num,
                out_point_num,
                weight_num,
                max_neighbor_num,
                neighbor_num_lst,
                neighbor_id_lstlst,
                conv_layer,
                residual_layer,
                residual_rate,
                neighbor_mask_lst,
                zeros_batch_outpn_outchannel,
            )

            self.layer_lst += [layer]

            in_point_num = out_point_num
            in_channel = out_channel

    # precompute the parameters so as to accelerate forwarding in testing mode
    def init_test_mode(self):
        for l in range(len(self.layer_lst)):
            layer_info = self.layer_lst[l]

            (
                in_channel,
                out_channel,
                in_pn,
                out_pn,
                weight_num,
                max_neighbor_num,
                neighbor_num_lst,
                neighbor_id_lstlst,
                conv_layer,
                residual_layer,
                residual_rate,
                neighbor_mask_lst,
                zeros_batch_outpn_outchannel,
            ) = layer_info

            if len(conv_layer) != 0:
                (
                    weights,
                    bias,
                    raw_w_weights,
                ) = conv_layer  # weight_num*(out_channel*in_channel)   out_point_num* max_neighbor_num* weight_num

                w_weights = ""

                w_weights = raw_w_weights * neighbor_mask_lst.view(
                    out_pn, max_neighbor_num, 1
                ).repeat(
                    1, 1, weight_num
                )  # out_pn*max_neighbor_num*weight_num

                weights = torch.einsum(
                    "pmw,wc->pmc", [w_weights, weights]
                )  # out_pn*max_neighbor_num*(out_channel*in_channel)
                weights = weights.view(
                    out_pn, max_neighbor_num, out_channel, in_channel
                )

                conv_layer = weights, bias

            ####compute output of residual layer####

            if len(residual_layer) != 0:
                (
                    weight_res,
                    p_neighbors_raw,
                ) = residual_layer  # out_channel*in_channel  out_pn*max_neighbor_num
                if in_pn != out_pn:
                    p_neighbors = torch.abs(p_neighbors_raw) * neighbor_mask_lst
                    p_neighbors_sum = p_neighbors.sum(1) + 1e-8  # out_pn
                    p_neighbors = p_neighbors / p_neighbors_sum.view(out_pn, 1).repeat(
                        1, max_neighbor_num
                    )

                    residual_layer = weight_res, p_neighbors

            self.layer_lst[l] = (
                in_channel,
                out_channel,
                in_pn,
                out_pn,
                weight_num,
                max_neighbor_num,
                neighbor_num_lst,
                neighbor_id_lstlst,
                conv_layer,
                residual_layer,
                residual_rate,
                neighbor_mask_lst,
                zeros_batch_outpn_outchannel,
            )

    # a faster mode for testing
    # input_pc batch*in_pn*in_channel
    # out_pc batch*out_pn*out_channel
    def forward_one_conv_layer_batch_during_test(
        self, in_pc, layer_info, is_final_layer=False
    ):
        batch = in_pc.shape[0]

        (
            in_channel,
            out_channel,
            in_pn,
            out_pn,
            weight_num,
            max_neighbor_num,
            neighbor_num_lst,
            neighbor_id_lstlst,
            conv_layer,
            residual_layer,
            residual_rate,
            neighbor_mask_lst,
            zeros_batch_outpn_outchannel,
        ) = layer_info

        device = in_pc.get_device()
        if device < 0:
            device = "cpu"
        # [16, 6891, 10]
        in_pc_pad = torch.cat(
            (in_pc, torch.zeros(batch, 1, in_channel).to(device)), 1
        )  # batch*(in_pn+1)*in_channel
        # 每个顶点的邻接点坐标/向量 [16, 6890, 10, 3]
        in_neighbors = in_pc_pad[
            :, neighbor_id_lstlst.to(device)
        ]  # batch*out_pn*max_neighbor_num*in_channel

        ####compute output of convolution layer####
        out_pc_conv = zeros_batch_outpn_outchannel.clone() # [16, 6890, 32] 全0

        if len(conv_layer) != 0:
            (
                weights,
                bias,
            ) = conv_layer  # weight_num*(out_channel*in_channel)   out_point_num* max_neighbor_num* weight_num
            # weights：[6890, 10, 32, 3] in_neighbors: [16, 6890, 10, 3]
            # out_neighbors: [16, 6890, 10, 32]
            # 对每个顶点的邻接顶点进行升维，得到邻接顶点对应的新的 32维 特征向量（高维空间坐标）此处已加权，全0
            out_neighbors = torch.einsum(
                "pmoi,bpmi->bpmo", [weights.to(device), in_neighbors]
            )  # batch*out_pn*max_neighbor_num*out_channel
            # [16, 6890, 32] 对邻居向量直接求和, 每个顶点吸收邻居信息后的“加权总和”
            out_pc_conv = out_neighbors.sum(2)

            out_pc_conv = out_pc_conv + bias # [32] bias每个顶点的基础形变位移？

            if is_final_layer == False: # 最后一层不激活
                out_pc_conv = self.relu(
                    out_pc_conv
                )  ##self.relu is defined in the init function

        # if(self.residual_rate==0):
        #    return out_pc
        ####compute output of residual layer####
        out_pc_res = zeros_batch_outpn_outchannel.clone()

        if len(residual_layer) != 0: # 第一层没有
            (
                weight_res, # ''
                p_neighbors, # 第二层是 [1925, 32])  vdPool (Vertex Density Pool) 中的池化权重，表示邻接顶点的权重
            ) = residual_layer  # out_channel*in_channel  out_pn*max_neighbor_num

            if in_channel != out_channel:
                in_pc_pad = torch.einsum("oi,bpi->bpo", [weight_res, in_pc_pad])

            out_pc_res = []
            if in_pn == out_pn:
                out_pc_res = in_pc_pad[:, 0:in_pn].clone()
            else:
                in_neighbors = in_pc_pad[ # 邻接顶点特征 [16, 1925, 32, 32] in_pc_pad是[16, 6891, 32]，1925中每个通过6890中指定的32顶点加权得到
                    :, neighbor_id_lstlst.to(device)
                ]  # batch*out_pn*max_neighbor_num*out_channel
                out_pc_res = torch.einsum( # [16, 1925, 32] 理解是下采样：1925顶点是对6890中指定的32顶点加权得到
                    "pm,bpmo->bpo", [p_neighbors.to(device), in_neighbors]
                ) # p_neighbors: [1925, 32] 这个只是0-1的权重学习得到 , in_neighbors:[16, 1925, 32, 32] 这个是顶点的具体向量值，从上一层的6890直接索引得到

        out_pc = out_pc_conv.to(device) * np.sqrt(1 - residual_rate) + out_pc_res.to( # 1层 out_pc_conv是1925的全0，out_pc_res是通过6890中加权得到
            device
        ) * np.sqrt(residual_rate)

        return out_pc

    # use in train mode. Slower than test mode
    # input_pc batch*in_pn*in_channel
    # out_pc batch*out_pn*out_channel
    def forward_one_conv_layer_batch(self, in_pc, layer_info, is_final_layer=False):
        batch = in_pc.shape[0]

        (
            in_channel,
            out_channel,
            in_pn,
            out_pn,
            weight_num,
            max_neighbor_num,
            neighbor_num_lst,
            neighbor_id_lstlst,
            conv_layer,
            residual_layer,
            residual_rate,
            neighbor_mask_lst,
            zeros_batch_outpn_outchannel,
        ) = layer_info
        # [16, 6890, 3] -> [16, 6891, 3]
        in_pc_pad = torch.cat(
            (in_pc, torch.zeros(batch, 1, in_channel).cuda()), 1
        )  # batch*(in_pn+1)*in_channel
        # [16, 6890, 10, 3] 每个顶点的邻接顶点，10表示最大邻接数 6890表示 无
        in_neighbors = in_pc_pad[
            :, neighbor_id_lstlst # 邻接表 [6890, 10] 点数可以不同，比如[1925, 32]
        ]  # batch*out_pn*max_neighbor_num*in_channel

        ####compute output of convolution layer####
        out_pc_conv = zeros_batch_outpn_outchannel.clone()

        if len(conv_layer) != 0:
            (
                weights, # [9, 96] = [9, 32*3] 9是系数，32*3是基矩阵，如果每个都存储就是 6980 * 96
                bias, # [32]
                raw_w_weights, # [6890, 10, 9]
            ) = conv_layer  # weight_num*(out_channel*in_channel)   out_point_num* max_neighbor_num* weight_num
            # neighbor_mask_lst [6890, 10]
            w_weights = raw_w_weights * neighbor_mask_lst.view(  # [6890, 10, 9] 每个邻接顶点的基矩阵系数
                out_pn, max_neighbor_num, 1
            ).repeat(
                1, 1, weight_num
            )  # out_pn*max_neighbor_num*weight_num

            weights = torch.einsum( # [6890, 10, 32, 3] 邻接顶点的升维+融合权重的矩阵
                "pmw,wc->pmc", [w_weights, weights]
            )  # out_pn*max_neighbor_num*(out_channel*in_channel)
            weights = weights.view(out_pn, max_neighbor_num, out_channel, in_channel)

            out_neighbors = torch.einsum( # 每个邻居进行升维+融合权重
                "pmoi,bpmi->bpmo", [weights, in_neighbors]
            )  # batch*out_pn*max_neighbor_num*out_channel

            out_pc_conv = out_neighbors.sum(2) # 根据上面的求和，每个顶点了融合邻居的信息

            out_pc_conv = out_pc_conv + bias

            if is_final_layer == False:
                out_pc_conv = self.relu(
                    out_pc_conv
                )  ##self.relu is defined in the init function

        ####compute output of residual layer####
        out_pc_res = zeros_batch_outpn_outchannel.clone()

        if len(residual_layer) != 0:
            (
                weight_res,
                p_neighbors_raw,
            ) = residual_layer  # out_channel*in_channel  out_pn*max_neighbor_num

            if in_channel != out_channel:
                in_pc_pad = torch.einsum("oi,bpi->bpo", [weight_res, in_pc_pad]) # 如果维度不同才进行变换，否则维度不变（不依赖基矩阵）

            out_pc_res = []
            if in_pn == out_pn:
                out_pc_res = in_pc_pad[:, 0:in_pn].clone()
            else:
                in_neighbors = in_pc_pad[
                    :, neighbor_id_lstlst # 这个邻接，如果400从1925采样，那么索引最大就是1925
                ]  # batch*out_pn*max_neighbor_num*out_channel

                p_neighbors = torch.abs(p_neighbors_raw) * neighbor_mask_lst
                p_neighbors_sum = p_neighbors.sum(1) + 1e-8  # out_pn
                p_neighbors = p_neighbors / p_neighbors_sum.view(out_pn, 1).repeat(
                    1, max_neighbor_num
                )

                out_pc_res = torch.einsum("pm,bpmo->bpo", [p_neighbors, in_neighbors]) # 没有权重矩阵，直接融合

        # print(out_pc_conv.shape, out_pc_res.shape)
        out_pc = out_pc_conv * np.sqrt(1 - residual_rate) + out_pc_res * np.sqrt(
            residual_rate
        )

        return out_pc

    def forward_till_layer_n(self, in_pc, layer_n):
        out_pc = in_pc.clone()

        for i in range(layer_n):
            if self.test_mode == False:
                out_pc = self.forward_one_conv_layer_batch(out_pc, self.layer_lst[i])
            else:
                out_pc = self.forward_one_conv_layer_batch_during_test(
                    out_pc, self.layer_lst[i]
                )
            print(f"layer:{i}, shape:{out_pc.shape}")

        # out_pc = self.final_linear(out_pc.transpose(1,2)).transpose(1,2) #batch*3*point_num

        return out_pc

    def forward_from_layer_n(self, in_pc, layer_n):
        out_pc = in_pc.clone()

        for i in range(layer_n, self.layer_num):
            if i < (self.layer_num - 1):
                if self.test_mode == False:
                    out_pc = self.forward_one_conv_layer_batch(
                        out_pc, self.layer_lst[i]
                    )
                else:
                    out_pc = self.forward_one_conv_layer_batch_during_test(
                        out_pc, self.layer_lst[i]
                    )
            else:
                if self.test_mode == False:
                    out_pc = self.forward_one_conv_layer_batch(
                        out_pc, self.layer_lst[i], is_final_layer=True
                    )
                else:
                    out_pc = self.forward_one_conv_layer_batch_during_test(
                        out_pc, self.layer_lst[i], is_final_layer=True
                    )

        return out_pc

    def forward_layer_n(self, in_pc, layer_n):
        out_pc = in_pc.clone()

        if layer_n < (self.layer_num - 1):
            if self.test_mode == False:
                out_pc = self.forward_one_conv_layer_batch(
                    out_pc, self.layer_lst[layer_n]
                )
            else:
                out_pc = self.forward_one_conv_layer_batch_during_test(
                    out_pc, self.layer_lst[layer_n]
                )
        else:
            if self.test_mode == False:
                out_pc = self.forward_one_conv_layer_batch(
                    out_pc, self.layer_lst[layer_n], is_final_layer=True
                )
            else:
                out_pc = self.forward_one_conv_layer_batch_during_test(
                    out_pc, self.layer_lst[layer_n], is_final_layer=True
                )

        return out_pc
