class SHECGNet(nn.Module):
    def __init__(self, n_classes):
        super(SHECGNet, self).__init__()
        self.signalFea = Net1D(
            in_channels=12,
            base_filters=64,  # 32 64
            ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            use_bn=False,
            use_do=False,
            n_classes=n_classes)
        self.imageFea = ResNet(BasicBlock, [3, 4, 6, 3],num_classes=n_classes)
        # cfgs = [
        #     # t, c, n, s, SE
        #     [1, 24, 2, 1, 0],
        #     [4, 48, 4, 2, 0],
        #     [4, 64, 4, 2, 0],
        #     [4, 128, 6, 2, 1],
        #     [6, 160, 9, 1, 1],
        #     [6, 256, 15, 2, 1],
        # ]
        # self.imageFea = EffNetV2(cfgs, num_classes=n_classes)

        self.image_trans = nn.Sequential(
            nn.Linear(in_features=180, out_features=32),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True)
        )
        self.signal_trans = nn.Sequential(
            nn.Conv1d(1024, 512, kernel_size=1),
            nn.Linear(in_features=20, out_features=32),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True)
        )

        self.cross_attn = CrossAttnBlock(
            dim=512, num_heads=8, mlp_ratio=4, qkv_bias=True)
        self.image_attn = CrossAttnBlock(
            dim=512, num_heads=8, mlp_ratio=4, qkv_bias=True)
        self.image_conv = nn.Conv1d(32, 32, kernel_size=1)

        self.down_image = nn.Linear(32, 1)
        self.down_signal = nn.Linear(32, 1)
        self.image_block = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 512)
        )
        self.signal_block = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 512)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.gate_param = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.image_dense = nn.Linear(512, n_classes)
        self.signal_dense = nn.Linear(512, n_classes)

    def forward(self,signal, ecgImage):
        image_fea = self.imageFea(ecgImage)
        signal_fea = self.signalFea(signal)
        # resnet_fea = image_fea
        #-----------------------转换结构---------------------------------------
        image_fea = image_fea.flatten(2)
        image_fea = self.image_trans(image_fea)  #[32,512,32]
        signal_fea = self.signal_trans(signal_fea) #[32,512,32]
        signal_fea = signal_fea.transpose(1, 2) #[32,32,512]
        image_fea = image_fea.transpose(1, 2) #[32,32,512]
        # ---------------------------------------------------------------------
        cross_fea, distill_cross = self.cross_attn(signal_fea, image_fea) #[32,32,512],[32,32,512]
        image_fea, distill_image = self.cross_attn(image_fea, image_fea)

        cross_fea = cross_fea.transpose(1, 2) #[32,512,32]
        image_fea = image_fea.transpose(1, 2) #[32,512,32]


        cross_fea = self.down_signal(cross_fea) #[32,512,1]
        cross_fea = cross_fea.squeeze()

        image_fea = self.down_image(image_fea) #[32,512,1]
        image_fea = image_fea.squeeze()

        #----------------------------------------------------------------------
        # resnet_fea = self.avgpool(resnet_fea)  #[32,512,1,1]
        # resnet_fea = torch.flatten(resnet_fea, 1) #[32,512]
        # image_fea = torch.tanh(self.gate_param)*image_fea+resnet_fea

        signal_output = self.signal_dense(cross_fea)
        image_output = self.image_dense(image_fea)

        ret = {
            'cross_fea': distill_cross,
            'image_fea': distill_image,
            "signal_output": signal_output,
            "image_output": image_output
        }
        return ret