import torch
import torch.nn as nn
import numpy as np
import os
from omegaconf import OmegaConf

class FullyConvAE400(nn.Module):
    def __init__(self, config_model, test_mode=False):
        super(FullyConvAE400, self).__init__()
        self.test_mode = test_mode
        self.channel_lst = config_model["channel_lst"]
        self.residual_rate_lst = config_model["residual_rate_lst"]
        self.weight_num_lst = config_model["weight_num_lst"]
        self.batch = config_model["batch"]
        self.relu = nn.ELU()

        # 1. 设定起始点数为 400
        self.point_num = 400 
        
        # 2. 加载 400 点的初始拓扑连接
        self.initial_connection_fn = config_model["initial_connection_fn"]
        data = np.load(self.initial_connection_fn)
        # 确保初始点数正确
        if data.shape[0] != self.point_num:
            print(f"[Warning] Initial connection file points ({data.shape[0]}) != 400")
            self.point_num = data.shape[0]

        self.neighbor_id_lstlst = data[:, 1:].reshape((self.point_num, -1, 2))[:, :, 0]
        self.neighbor_num_lst = np.array(data[:, 0])

        # 3. 准备层级加载路径
        self.connection_folder = config_model["connection_folder"]
        self.connection_layer_lst = OmegaConf.to_object(config_model["connection_layer_lst"])
        
        self.connection_layer_fn_lst = []
        fn_lst = os.listdir(self.connection_folder)
        for layer_name in self.connection_layer_lst:
            pattern = "_" + layer_name + "."
            find_fn = False
            for fn in fn_lst:
                if (pattern in fn) and (fn.endswith(".npy") or fn.endswith(".npz")):
                    self.connection_layer_fn_lst.append(os.path.join(self.connection_folder, fn))
                    find_fn = True
                    break
            if not find_fn:
                raise FileNotFoundError(f"Missing connection file for layer: {layer_name}")

        # 4. 初始化所有层
        self.init_layers(self.batch)

    def init_layers(self, batch):
        self.layer_lst = []
        self.layer_num = len(self.channel_lst)
        
        in_point_num = self.point_num
        in_channel = 3

        for l in range(self.layer_num):
            out_channel = self.channel_lst[l]
            weight_num = self.weight_num_lst[l]
            residual_rate = self.residual_rate_lst[l]

            connection_info = np.load(self.connection_layer_fn_lst[l])
            out_point_num = connection_info.shape[0]
            
            neighbor_num_lst = torch.FloatTensor(connection_info[:, 0].astype(float)).cuda()
            neighbor_id_lstlst_raw = connection_info[:, 1:].reshape((out_point_num, -1, 2))[:, :, 0]
            
            # --- 核心修复：重定向 Padding Index ---
            # 原有的 .npy 里面可能存的是 6890 这种超出 400 范围的索引
            # 我们需要将其强制指向当前层的 Padding 索引 (即 in_point_num)
            neighbor_id_lstlst_raw[neighbor_id_lstlst_raw >= in_point_num] = in_point_num
            neighbor_id_lstlst = torch.LongTensor(neighbor_id_lstlst_raw).cuda()
            
            max_neighbor_num = neighbor_id_lstlst.shape[1]
            avg_neighbor_num = max(1, round(neighbor_num_lst.mean().item()))

            # Mask 逻辑
            pc_mask = torch.ones(in_point_num + 1).cuda()
            pc_mask[in_point_num] = 0
            neighbor_mask_lst = pc_mask[neighbor_id_lstlst].contiguous()

            zeros_batch_outpn_outchannel = torch.zeros((batch, out_point_num, out_channel)).cuda()

            conv_layer = ""
            if residual_rate < 1:
                weights = nn.Parameter(torch.randn(weight_num, out_channel * in_channel).cuda())
                bias = nn.Parameter(torch.zeros(out_channel).cuda())
                w_weights = nn.Parameter(torch.randn(out_point_num, max_neighbor_num, weight_num).cuda() / (avg_neighbor_num * weight_num))
                self.register_parameter(f"weights{l}", weights)
                self.register_parameter(f"bias{l}", bias)
                self.register_parameter(f"w_weights{l}", w_weights)
                conv_layer = (weights, bias, w_weights)

            residual_layer = ""
            if residual_rate > 0:
                p_neighbors, weight_res = "", ""
                if out_point_num != in_point_num:
                    p_neighbors = nn.Parameter((torch.randn(out_point_num, max_neighbor_num) / avg_neighbor_num).cuda())
                    self.register_parameter(f"p_neighbors{l}", p_neighbors)
                if out_channel != in_channel:
                    weight_res = nn.Parameter((torch.randn(out_channel, in_channel) / out_channel).cuda())
                    self.register_parameter(f"weight_res{l}", weight_res)
                residual_layer = (weight_res, p_neighbors)

            layer = (in_channel, out_channel, in_point_num, out_point_num, weight_num, max_neighbor_num,
                     neighbor_num_lst, neighbor_id_lstlst, conv_layer, residual_layer, residual_rate,
                     neighbor_mask_lst, zeros_batch_outpn_outchannel)
            
            self.layer_lst.append(layer)
            in_point_num = out_point_num
            in_channel = out_channel

    def forward_one_conv_layer_batch(self, in_pc, layer_info, is_final_layer=False):
        batch = in_pc.shape[0]
        (in_channel, out_channel, in_pn, out_pn, weight_num, max_neighbor_num,
         neighbor_num_lst, neighbor_id_lstlst, conv_layer, residual_layer, 
         residual_rate, neighbor_mask_lst, zeros_batch_outpn_outchannel) = layer_info

        # 1. Padding (增加一个全0的虚点在索引 in_pn 处)
        in_pc_pad = torch.cat((in_pc, torch.zeros(batch, 1, in_channel).to(in_pc.device)), 1)
        in_neighbors = in_pc_pad[:, neighbor_id_lstlst] # [B, out_pn, max_neighbor, in_C]

        # 2. Convolution 部分
        out_pc_conv = zeros_batch_outpn_outchannel.clone()
        if len(conv_layer) != 0:
            weights, bias, raw_w_weights = conv_layer
            w_weights = raw_w_weights * neighbor_mask_lst.view(out_pn, max_neighbor_num, 1).repeat(1, 1, weight_num)
            
            # 动态生成每一点的权重矩阵
            eff_weights = torch.einsum("pmw,wc->pmc", [w_weights, weights])
            eff_weights = eff_weights.view(out_pn, max_neighbor_num, out_channel, in_channel)
            
            out_neighbors = torch.einsum("pmoi,bpmi->bpmo", [eff_weights, in_neighbors])
            out_pc_conv = out_neighbors.sum(2) + bias
            if not is_final_layer:
                out_pc_conv = self.relu(out_pc_conv)

        # 3. Residual / Pooling 部分
        out_pc_res = zeros_batch_outpn_outchannel.clone()
        if len(residual_layer) != 0:
            weight_res, p_neighbors_raw = residual_layer
            
            res_in = in_pc_pad
            if in_channel != out_channel:
                res_in = torch.einsum("oi,bpi->bpo", [weight_res, res_in])
            
            if in_pn == out_pn:
                out_pc_res = res_in[:, :in_pn]
            else:
                p_neighbors = torch.abs(p_neighbors_raw) * neighbor_mask_lst
                p_neighbors = p_neighbors / (p_neighbors.sum(1, keepdim=True) + 1e-8)
                
                # 重新抓取变换后的邻居
                res_in_neighbors = res_in[:, neighbor_id_lstlst]
                out_pc_res = torch.einsum("pm,bpmo->bpo", [p_neighbors, res_in_neighbors])

        # 4. 融合
        out_pc = out_pc_conv * np.sqrt(1 - residual_rate) + out_pc_res * np.sqrt(residual_rate)
        return out_pc

    def forward_till_layer_n(self, in_pc, layer_n):
        out_pc = in_pc
        for i in range(layer_n):
            out_pc = self.forward_one_conv_layer_batch(out_pc, self.layer_lst[i])
        return out_pc

    def forward_from_layer_n(self, in_pc, layer_n):
        out_pc = in_pc
        for i in range(layer_n, self.layer_num):
            is_final = (i == self.layer_num - 1)
            out_pc = self.forward_one_conv_layer_batch(out_pc, self.layer_lst[i], is_final_layer=is_final)
        return out_pc