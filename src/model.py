import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import abstractmethod
from transformers.models.gpt2.modeling_gpt2 import GPT2Model

class BaseModel(nn.Module):
    def __init__(self, input_dim, output_dim, seq_len=7, horizon=1):
        super(BaseModel, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.seq_len = seq_len
        self.horizon = horizon


    @abstractmethod
    def forward(self):
        raise NotImplementedError


    def param_num(self):
        return sum([param.nelement() for param in self.parameters()])



class Hypergraph1(nn.Module):
    def __init__(self, args):
        super(Hypergraph1, self).__init__()
        self.args = args
        
        # Create fusion layers for each crime type
        self.fusion_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(args.multi_num + 1, args.latdim),
                nn.LeakyReLU(),
                nn.Linear(args.latdim, 1)
            ) for _ in range(args.cateNum)
        ])
        
        # Add attention mechanism to fuse multi-source data
        self.attention = nn.ModuleList([
            nn.Sequential(
                nn.Linear(args.latdim, 1),
                nn.Sigmoid()
            ) for _ in range(args.cateNum)
        ])
    
    def forward(self, embeds, others):
        # embeds: [16,16,7,77,4] - [batch, latdim, seq_len, areaNum, cateNum]
        # others: [16,16,7,77,10] - [batch, latdim, seq_len, areaNum, multi_num]
        
        batch_size = embeds.shape[0]
        latdim = embeds.shape[1]
        seq_len = embeds.shape[2]
        area_num = embeds.shape[3]
        cate_num = embeds.shape[4]
        
        # Initialize output tensor
        updated_embeds = torch.zeros_like(embeds)
        
        # Process each crime type separately
        for c in range(cate_num):
            # Extract current crime type data
            crime_data = embeds[:, :, :, :, c]  # [16, 16, 7, 77]
            
            # Calculate attention weights for multi-source data
            attn_weights = self.attention[c](others.permute(0, 2, 3, 4, 1))  # [16, 7, 77, 10, 1]
            
            # Apply attention weights to multi-source data
            weighted_others = others * attn_weights.permute(0, 4, 1, 2, 3)  # [16, 16, 7, 77, 10]
            
            # Concatenate crime data and aggregated multi-source data
            combined = torch.cat([
                crime_data.unsqueeze(-1),  # [32, 16,7,77, 1]
                weighted_others  # [32, 16,7,77,10]
            ], dim=-1)  # [32,16, 7, 77, 11]
            
            # Process through fusion layer
            fused = self.fusion_layers[c](combined)  # [32, 16, 7, 77, 16]
            
            # Update embeddings for corresponding crime type
            updated_embeds[:, :, :, :, c] = fused[:, :, :, :, 0]
        

        loss_rec = 0
        return updated_embeds, loss_rec
        

class Hypergraph2(nn.Module):
    def __init__(self, args):
        super(Hypergraph2, self).__init__()
        self.args = args
        
        # Initialize hypergraph adjacency matrix
        self.adj = nn.Parameter(torch.Tensor(torch.randn([args.seq_len, args.hyperNum, args.areaNum * args.cateNum])), requires_grad=True)
        
        self.Conv = nn.Conv3d(args.latdim, args.latdim, kernel_size=1)
        self.act1 = nn.LeakyReLU()
        self.finetune_adj = nn.Parameter(torch.Tensor(torch.randn([args.seq_len, int(args.del_hyperedges * args.hyperNum), args.areaNum * args.cateNum])), requires_grad=True)
        

    def forward(self, embeds, keep_hyperedges2=None):  # embeds [16,16,7,77,4]
        args = self.args
       
        if keep_hyperedges2 is not None:
            
            if not keep_hyperedges2.requires_grad:
                keep_hyperedges2.requires_grad = True
            

            if not self.finetune_adj.requires_grad:
                self.finetune_adj.requires_grad = True
            
           
            adj_new = torch.cat([keep_hyperedges2, self.finetune_adj], dim=1)

            self.adj = nn.Parameter(adj_new)
        adj = self.adj
        tpadj = adj.transpose(2, 1)
        embeds_cate = embeds.contiguous().view(embeds.shape[0], args.latdim, args.seq_len, -1)  #[16,16,7,77*14]
        hyperEmbeds = self.act1(torch.einsum('thn,bdtn->bdth', adj, embeds_cate))  #[16,16,7,77*14]
        retEmbeds = self.act1(torch.einsum('tnh,bdth->bdtn', tpadj, hyperEmbeds))
        retEmbeds = retEmbeds.view(embeds.shape[0], args.latdim, args.seq_len, args.areaNum, args.cateNum)
         
        return retEmbeds

class TemporalEmbedding(nn.Module):
    def __init__(self, features):
        super(TemporalEmbedding, self).__init__()

        self.time = 7
        # temporal embeddings
        self.time_week = nn.Parameter(torch.empty(self.time, features))
        nn.init.xavier_uniform_(self.time_week)

        self.time_month = nn.Parameter(torch.empty(12, features))
        nn.init.xavier_uniform_(self.time_month)

    def forward(self, x):  # x [16,7,77,2]
        week_emb = x[..., 0]
        time_week = self.time_week[
            (week_emb[:, -1, :]).type(torch.LongTensor)
        ]
        time_week = time_week.transpose(1, 2).unsqueeze(-1)   #[64,256,77,1]

        month_emb = x[..., 1]
        time_month = self.time_month[
            (month_emb[:, -1, :]).type(torch.LongTensor)
        ]
        time_month = time_month.transpose(1, 2).unsqueeze(-1)

        # temporal embeddings
        tem_emb = time_week + time_month
        return tem_emb   # [64,256,250,1]

class PFA(nn.Module):
    def __init__(self, device="cuda:0", gpt_layers=6, U=1):
        super(PFA, self).__init__()
        self.device = device if isinstance(device, str) else str(device)
        self.gpt2 = GPT2Model.from_pretrained(
            "/home/dukeqing/ST-LLM-main/gpt2", 
            output_attentions=True, 
            output_hidden_states=True,
            local_files_only=True
        )
        self.gpt2.h = self.gpt2.h[:gpt_layers]
        self.U = int(U)

        for layer_index, layer in enumerate(self.gpt2.h):
            for name, param in layer.named_parameters():
                if layer_index < gpt_layers - self.U:
                    if "ln" in name or "wpe" in name:
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
                else:
                    if "mlp" in name:
                        param.requires_grad = False
                    else:
                        param.requires_grad = True

    def forward(self, x):
        return self.gpt2(inputs_embeds=x).last_hidden_state

class spa_cnn_local(nn.Module):
    def __init__(self, input_dim, output_dim, args):
        super(spa_cnn_local, self).__init__()
        
        self.spaConv1 = nn.Conv2d(input_dim, output_dim, kernel_size=[args.kernelSize, args.cateNum], stride=1, padding=[int((args.kernelSize-1)/2), 0])
        self.spaConv2 = nn.Conv2d(input_dim, output_dim, kernel_size=[args.kernelSize, args.cateNum], stride=1, padding=[int((args.kernelSize-1)/2),  0])
        self.spaConv3 = nn.Conv2d(input_dim, output_dim, kernel_size=[args.kernelSize, args.cateNum], stride=1, padding=[int((args.kernelSize-1)/2),  0])
        self.spaConv4 = nn.Conv2d(input_dim, output_dim, kernel_size=[args.kernelSize, args.cateNum], stride=1, padding=[int((args.kernelSize-1)/2),  0])
        self.drop = nn.Dropout(args.dropRateL)
        self.act_lr = nn.LeakyReLU()   # Each crime type uses a separate convolution layer

    def forward(self, embeds):
        cate_1 = self.drop(self.spaConv1(embeds))
        cate_2 = self.drop(self.spaConv2(embeds))
        cate_3 = self.drop(self.spaConv3(embeds))
        cate_4 = self.drop(self.spaConv4(embeds))
        spa_cate = torch.cat([cate_1, cate_2, cate_3, cate_4], dim=-1)
        return self.act_lr(spa_cate + embeds)   # Residual connection helps gradient flow and feature retention

# Local Temporal cnn
class tem_cnn_local(nn.Module):
    def __init__(self, input_dim, output_dim, args):
        super(tem_cnn_local, self).__init__()
        self.temConv1 = nn.Conv3d(input_dim, output_dim, stride=[1, 1, 1], kernel_size=[1, args.kernelSize, args.cateNum], padding=[0, int((args.kernelSize-1)/2), 0])
        self.temConv2 = nn.Conv3d(input_dim, output_dim, stride=[1, 1, 1], kernel_size=[1, args.kernelSize, args.cateNum], padding=[0, int((args.kernelSize-1)/2), 0])
        self.temConv3 = nn.Conv3d(input_dim, output_dim, stride=[1, 1, 1], kernel_size=[1, args.kernelSize, args.cateNum], padding=[0, int((args.kernelSize-1)/2), 0])
        self.temConv4 = nn.Conv3d(input_dim, output_dim, stride=[1, 1, 1], kernel_size=[1, args.kernelSize, args.cateNum], padding=[0, int((args.kernelSize-1)/2), 0])
        self.act_lr = nn.LeakyReLU()
        self.drop = nn.Dropout(args.dropRateL)
    def forward(self, embeds):    # No convolution on spatial dimension, only process time dimension, covering four crime types
        cate_1 = self.drop(self.temConv1(embeds))
        cate_2 = self.drop(self.temConv2(embeds))
        cate_3 = self.drop(self.temConv3(embeds))
        cate_4 = self.drop(self.temConv4(embeds))
        tem_cate = torch.cat([cate_1, cate_2, cate_3, cate_4], dim=-1)
        return self.act_lr(tem_cate + embeds)


class Transform_3d(nn.Module):
    def __init__(self, args):
        super(Transform_3d, self).__init__()
        self.BN = nn.BatchNorm3d(args.latdim)
        self.Conv1 = nn.Conv3d(args.latdim, args.latdim, kernel_size=1)

    def forward(self, embeds):
        embeds_BN = self.BN(embeds)
        embeds1 = self.Conv1(embeds_BN)
        return embeds1

class STMHH(BaseModel):
    def __init__(self, args):
        # Call parent class constructor and pass necessary parameters
        super(STMHH, self).__init__(
            input_dim=args.multi_num + args.cateNum,  # Input dimension is sum of multi-source data and crime type count
            output_dim=args.cateNum,  # Output dimension is crime type count
            seq_len=args.seq_len,  # Time sequence length
            horizon=args.horizon  # Prediction horizon
        )
        self.args = args
        self.num_nodes = args.areaNum
        self.bs = args.bs
        self.gpt_channel = 256
        self.to_gpt_channel = 768
        self.gpt_channel_crime = 128
        self.output_len = args.output_dim
        
        # Add missing attributes
        self.device = args.device if hasattr(args, 'device') else "cuda:0"
        self.llm_layer = args.llm_layer if hasattr(args, 'llm_layer') else 6
        self.U = args.U if hasattr(args, 'U') else 1

        self.dimConv_in = nn.Conv3d(1, args.latdim, kernel_size=1, padding=0, bias=True)
        self.dimConv_in_other = nn.Conv3d(1, args.latdim, kernel_size=1, padding=0, bias=True)
        self.hypergraph1 = Hypergraph1(args)
        self.hypergraph2 = Hypergraph2(args)
        self.Temb = TemporalEmbedding(self.gpt_channel)
        self.gpt = PFA(device=self.device, gpt_layers=self.llm_layer, U=self.U)
        self.start_conv_1 = nn.Conv2d(
           args.latdim * self.seq_len, self.gpt_channel_crime, kernel_size=(1, 1)
        )
        self.start_conv_2 = nn.Conv2d(
           args.latdim * self.seq_len, self.gpt_channel_crime, kernel_size=(1, 1)
        )
        self.start_conv_3 = nn.Conv2d(
           args.latdim * self.seq_len, self.gpt_channel_crime, kernel_size=(1, 1)
        )
        self.start_conv_4 = nn.Conv2d(
           args.latdim * self.seq_len, self.gpt_channel_crime, kernel_size=(1, 1)
        )
        self.feature_fusion = nn.Conv2d(
            self.gpt_channel_crime * 4+self.gpt_channel, self.to_gpt_channel, kernel_size=(1, 1)
        )
        self.regression_layer = nn.Conv2d(
            self.to_gpt_channel, args.latdim*args.cateNum, kernel_size=(1, 1)
        )
        # Define four nonlinear transformation layers
        self.transform_1 = nn.Sequential(
            nn.Conv2d(args.latdim, 8, kernel_size=1),
            nn.LeakyReLU(),
            nn.Conv2d(8, 1, kernel_size=1)
        )
        
        self.transform_2 = nn.Sequential(
            nn.Conv2d(args.latdim, 8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1)
        )
        
        self.transform_3 = nn.Sequential(
            nn.Conv2d(args.latdim, 8, kernel_size=1),
            nn.Tanh(),
            nn.Conv2d(8, 1, kernel_size=1)
        )
        
        self.transform_4 = nn.Sequential(
            nn.Conv2d(args.latdim, 8, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(8, 1, kernel_size=1)
        )

        self.spa_cnn_local1 = spa_cnn_local(args.latdim, args.latdim, args)
        self.spa_cnn_local2 = spa_cnn_local(args.latdim, args.latdim, args)
        self.tem_cnn_local1 = tem_cnn_local(args.latdim, args.latdim, args)
        self.tem_cnn_local2 = tem_cnn_local(args.latdim, args.latdim, args)

        self.local_tra = Transform_3d(args)
        self.global_tra = Transform_3d(args)

        self.dimConv_local = nn.Conv2d(args.latdim, 1, kernel_size=1, padding=0, bias=True)
        self.dimConv_global = nn.Conv2d(args.latdim, 1, kernel_size=1, padding=0, bias=True)
    def forward(self, crime_data, multis_data, time_data=None,high_grad_adj_no_grad=None):   
        # Ensure input data type is float32
        crime_data = crime_data.float()
        multis_data = multis_data.float()
        
        # Complete forward propagation logic
        time_data = time_data.float()

        # Build crime pattern hypergraph, update node embeddings
        embeds_crime = self.dimConv_in(crime_data.unsqueeze(1))  # [16,16,7,77,4]
        embeds_other = self.dimConv_in_other(multis_data.unsqueeze(1))  # [16,16,7,77,10]
        crime_patterns, rec_loss = self.hypergraph1(embeds_crime, embeds_other)
      
      
        if high_grad_adj_no_grad is not None:
            self.keep_hyperedges2 = high_grad_adj_no_grad
            crime_global = self.hypergraph2(crime_patterns,self.keep_hyperedges2)      # [16,16,7,77,4]
        else:
            crime_global = self.hypergraph2(crime_patterns)      # [16,16,7,77,4]

        tem_emb = self.Temb(time_data)   # [16,256,77,1]
        # Transform crime_global dimensions, 4 [16,128,77,1]
        crime_1 = crime_global[...,0].transpose(1, 3).contiguous()
        crime_pattern_1 = self.start_conv_1(crime_1.view(self.bs, self.num_nodes, -1).transpose(1, 2).unsqueeze(-1))
        crime_2 = crime_global[...,1].transpose(1, 3).contiguous()
        crime_pattern_2 = self.start_conv_2(crime_2.view(self.bs, self.num_nodes, -1).transpose(1, 2).unsqueeze(-1))
        crime_3 = crime_global[...,2].transpose(1, 3).contiguous()
        crime_pattern_3 = self.start_conv_3(crime_3.view(self.bs, self.num_nodes, -1).transpose(1, 2).unsqueeze(-1))
        crime_4 = crime_global[...,3].transpose(1, 3).contiguous()
        crime_pattern_4 = self.start_conv_4(crime_4.view(self.bs, self.num_nodes, -1).transpose(1, 2).unsqueeze(-1))

        crime_pattern_all = torch.cat([crime_pattern_1, crime_pattern_2, crime_pattern_3, crime_pattern_4,tem_emb], dim=1)

        data_st = self.feature_fusion(crime_pattern_all)  # [16,768,77,4]
        data_st = data_st.permute(0, 2, 1, 3).squeeze(-1)
        data_st = self.gpt(data_st)
        data_st = data_st.permute(0, 2, 1).unsqueeze(-1)   #[16,768,77,1]

        prediction = self.regression_layer(data_st)   #[16,4,77,1]
        prediction = prediction.view(self.bs, self.args.latdim, self.args.cateNum,self.args.areaNum, self.args.horizon).permute(0, 1, 3, 4, 2)
        eb_tra_global = self.global_tra(prediction)  # [16,16,168,1,4]
        eb_tra_global = eb_tra_global.squeeze(3)  # [16,168,16,4]
     
        # Separate predictions for four categories
        pred_1 = eb_tra_global[:, :, :, 0:1]  # [16,1,77,1]
        pred_2 = eb_tra_global[:, :, :, 1:2]  # [16,1,77,1]
        pred_3 = eb_tra_global[:, :, :, 2:3]  # [16,1,77,1]
        pred_4 = eb_tra_global[:, :, :, 3:4]  # [16,1,77,1]
        
        
        # Apply nonlinear transformation
        pred_1_transformed = self.transform_1(pred_1)  # [16,1,77,1]
        pred_2_transformed = self.transform_2(pred_2)  # [16,1,77,1]
        pred_3_transformed = self.transform_3(pred_3)  # [16,1,77,1]
        pred_4_transformed = self.transform_4(pred_4)  # [16,1,77,1]
        
      
        prediction_new = torch.cat([
            pred_1_transformed,
            pred_2_transformed,
            pred_3_transformed,
            pred_4_transformed
        ], dim=1)  # [16,4,77,1]

        return prediction_new,rec_loss
        