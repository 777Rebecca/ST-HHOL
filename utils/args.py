import argparse

def get_public_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--model_name', type=str, default='')
    parser.add_argument('--seed', type=int, default=2025)

    parser.add_argument('--bs', type=int, default=16)
    # seq_len denotes input history length, horizon denotes output future length
    parser.add_argument('--seq_len', type=int, default=7)
    parser.add_argument('--horizon', type=int, default=1)
    parser.add_argument('--input_dim', type=int, default=24)
    parser.add_argument('--output_dim', type=int, default=4)
#self_epoch_max
    parser.add_argument('--mode', type=str, default='train')
    parser.add_argument('--max_epochs', type=int, default=150)
    parser.add_argument('--self_epoch_max', type=int, default=50)
    parser.add_argument('--patience', type=int, default=15)

    parser.add_argument('--begin_month', type=int, default=5)
    parser.add_argument('--end_month', type=int, default=14)
    parser.add_argument('--areaNum', type=int, default=77)
    parser.add_argument('--cateNum', type=int, default=4)
    parser.add_argument('--multi_num', type=int, default=18)
    parser.add_argument('--latdim', type=int, default=16)
    parser.add_argument('--hyperNum', type=int, default=32)
    parser.add_argument('--rec_loss_weight', type=float, default=0.1)
    parser.add_argument('--del_hyperedges', type=float, default=0.2)
    parser.add_argument('--llm_layer', type=int, default=1)
    parser.add_argument('--U', type=int, default=2)
    parser.add_argument('--mi_loss_weight', type=float, default=5)
    parser.add_argument('--kernelSize', default=3, type=int, help='size of kernel')
    parser.add_argument('--dropRateL', default=0.2, type=float, help='drop rate for local encoder')
    parser.add_argument('--t', default=0.05, type=float, help='temperature')
    parser.add_argument('--cr_loss_weight', default=1, type=float, help='contrastive loss rate')
    return parser