# Research Papers Index

Primary sources for the methods taught in this course, in the order they appear. Each lesson links back here and adds its own reading list. Newer work (for example the latest DINO, SAM and YOLO releases) is added to the matching lesson only after it has been checked against the official paper or documentation.

How to read a paper is covered in [Reading Research Papers](../../05_Latest_AI_Research/06_Research_Papers/README.md).

[Back to References](../README.md)

## Classical machine learning

| Method | Paper | Source |
|--------|-------|--------|
| Random Forest | L. Breiman, "Random Forests", *Machine Learning*, 2001 | [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324) |
| XGBoost | T. Chen, C. Guestrin, "XGBoost: A Scalable Tree Boosting System", KDD 2016 | [arXiv:1603.02754](https://arxiv.org/abs/1603.02754) |
| CatBoost | L. Prokhorenkova et al., "CatBoost: unbiased boosting with categorical features", NeurIPS 2018 | [arXiv:1706.09516](https://arxiv.org/abs/1706.09516) |
| t-SNE | L. van der Maaten, G. Hinton, "Visualizing Data using t-SNE", JMLR 2008 | [JMLR](https://www.jmlr.org/papers/v9/vandermaaten08a.html) |
| UMAP | L. McInnes, J. Healy, J. Melville, "UMAP: Uniform Manifold Approximation and Projection", 2018 | [arXiv:1802.03426](https://arxiv.org/abs/1802.03426) |

## Self-supervised learning

| Method | Paper | Source |
|--------|-------|--------|
| MoCo | K. He et al., "Momentum Contrast for Unsupervised Visual Representation Learning", CVPR 2020 | [arXiv:1911.05722](https://arxiv.org/abs/1911.05722) |
| SimCLR | T. Chen et al., "A Simple Framework for Contrastive Learning of Visual Representations", ICML 2020 | [arXiv:2002.05709](https://arxiv.org/abs/2002.05709) |
| BYOL | J.-B. Grill et al., "Bootstrap Your Own Latent", NeurIPS 2020 | [arXiv:2006.07733](https://arxiv.org/abs/2006.07733) |
| DINO | M. Caron et al., "Emerging Properties in Self-Supervised Vision Transformers", ICCV 2021 | [arXiv:2104.14294](https://arxiv.org/abs/2104.14294) |
| DINOv2 | M. Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", 2023 | [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) |

## Reinforcement learning

| Method | Paper | Source |
|--------|-------|--------|
| DQN | V. Mnih et al., "Playing Atari with Deep Reinforcement Learning", 2013 | [arXiv:1312.5602](https://arxiv.org/abs/1312.5602) |
| PPO | J. Schulman et al., "Proximal Policy Optimization Algorithms", 2017 | [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) |

## Deep learning building blocks

| Method | Paper | Source |
|--------|-------|--------|
| Adam | D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015 | [arXiv:1412.6980](https://arxiv.org/abs/1412.6980) |
| AdamW | I. Loshchilov, F. Hutter, "Decoupled Weight Decay Regularization", ICLR 2019 | [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) |
| Batch Normalization | S. Ioffe, C. Szegedy, ICML 2015 | [arXiv:1502.03167](https://arxiv.org/abs/1502.03167) |
| Layer Normalization | J. L. Ba, J. R. Kiros, G. E. Hinton, 2016 | [arXiv:1607.06450](https://arxiv.org/abs/1607.06450) |
| GELU | D. Hendrycks, K. Gimpel, "Gaussian Error Linear Units (GELUs)", 2016 | [arXiv:1606.08415](https://arxiv.org/abs/1606.08415) |
| Knowledge distillation | G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural Network", 2015 | [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) |
| Transformer | A. Vaswani et al., "Attention Is All You Need", NeurIPS 2017 | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |

## Generative models

| Method | Paper | Source |
|--------|-------|--------|
| VAE | D. P. Kingma, M. Welling, "Auto-Encoding Variational Bayes", ICLR 2014 | [arXiv:1312.6114](https://arxiv.org/abs/1312.6114) |
| GAN | I. Goodfellow et al., "Generative Adversarial Nets", NeurIPS 2014 | [arXiv:1406.2661](https://arxiv.org/abs/1406.2661) |
| DDPM | J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS 2020 | [arXiv:2006.11239](https://arxiv.org/abs/2006.11239) |
| Latent Diffusion | R. Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models", CVPR 2022 | [arXiv:2112.10752](https://arxiv.org/abs/2112.10752) |

## CNN architectures

| Architecture | Paper | Source |
|--------------|-------|--------|
| LeNet | Y. LeCun et al., "Gradient-Based Learning Applied to Document Recognition", *Proc. IEEE*, 1998 | [doi:10.1109/5.726791](https://doi.org/10.1109/5.726791) |
| AlexNet | A. Krizhevsky, I. Sutskever, G. E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks", NeurIPS 2012 | [NeurIPS proceedings](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) |
| VGG | K. Simonyan, A. Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition", ICLR 2015 | [arXiv:1409.1556](https://arxiv.org/abs/1409.1556) |
| GoogLeNet | C. Szegedy et al., "Going Deeper with Convolutions", CVPR 2015 | [arXiv:1409.4842](https://arxiv.org/abs/1409.4842) |
| ResNet | K. He et al., "Deep Residual Learning for Image Recognition", CVPR 2016 | [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) |
| DenseNet | G. Huang et al., "Densely Connected Convolutional Networks", CVPR 2017 | [arXiv:1608.06993](https://arxiv.org/abs/1608.06993) |
| MobileNet | A. G. Howard et al., "MobileNets", 2017 | [arXiv:1704.04861](https://arxiv.org/abs/1704.04861) |
| EfficientNet | M. Tan, Q. V. Le, ICML 2019 | [arXiv:1905.11946](https://arxiv.org/abs/1905.11946) |
| ConvNeXt | Z. Liu et al., "A ConvNet for the 2020s", CVPR 2022 | [arXiv:2201.03545](https://arxiv.org/abs/2201.03545) |

## Object detection

| Method | Paper | Source |
|--------|-------|--------|
| R-CNN | R. Girshick et al., "Rich feature hierarchies...", CVPR 2014 | [arXiv:1311.2524](https://arxiv.org/abs/1311.2524) |
| Fast R-CNN | R. Girshick, ICCV 2015 | [arXiv:1504.08083](https://arxiv.org/abs/1504.08083) |
| Faster R-CNN | S. Ren et al., NeurIPS 2015 | [arXiv:1506.01497](https://arxiv.org/abs/1506.01497) |
| YOLO (v1) | J. Redmon et al., "You Only Look Once", CVPR 2016 | [arXiv:1506.02640](https://arxiv.org/abs/1506.02640) |
| SSD | W. Liu et al., "SSD: Single Shot MultiBox Detector", ECCV 2016 | [arXiv:1512.02325](https://arxiv.org/abs/1512.02325) |
| RetinaNet | T.-Y. Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017 | [arXiv:1708.02002](https://arxiv.org/abs/1708.02002) |
| DETR | N. Carion et al., "End-to-End Object Detection with Transformers", ECCV 2020 | [arXiv:2005.12872](https://arxiv.org/abs/2005.12872) |
| RT-DETR | Y. Zhao et al., "DETRs Beat YOLOs on Real-time Object Detection", CVPR 2024 | [arXiv:2304.08069](https://arxiv.org/abs/2304.08069) |
| OWL-ViT | M. Minderer et al., "Simple Open-Vocabulary Object Detection with Vision Transformers", ECCV 2022 | [arXiv:2205.06230](https://arxiv.org/abs/2205.06230) |
| Grounding DINO | S. Liu et al., 2023 | [arXiv:2303.05499](https://arxiv.org/abs/2303.05499) |

## Segmentation

| Method | Paper | Source |
|--------|-------|--------|
| FCN | J. Long, E. Shelhamer, T. Darrell, CVPR 2015 | [arXiv:1411.4038](https://arxiv.org/abs/1411.4038) |
| U-Net | O. Ronneberger, P. Fischer, T. Brox, MICCAI 2015 | [arXiv:1505.04597](https://arxiv.org/abs/1505.04597) |
| SegNet | V. Badrinarayanan, A. Kendall, R. Cipolla, TPAMI 2017 | [arXiv:1511.00561](https://arxiv.org/abs/1511.00561) |
| DeepLabv3 | L.-C. Chen et al., "Rethinking Atrous Convolution for Semantic Image Segmentation", 2017 | [arXiv:1706.05587](https://arxiv.org/abs/1706.05587) |
| Mask R-CNN | K. He et al., ICCV 2017 | [arXiv:1703.06870](https://arxiv.org/abs/1703.06870) |
| Segment Anything | A. Kirillov et al., ICCV 2023 | [arXiv:2304.02643](https://arxiv.org/abs/2304.02643) |

## Vision Transformers and vision-language models

| Method | Paper | Source |
|--------|-------|--------|
| ViT | A. Dosovitskiy et al., "An Image is Worth 16x16 Words", ICLR 2021 | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) |
| DeiT | H. Touvron et al., "Training data-efficient image transformers...", ICML 2021 | [arXiv:2012.12877](https://arxiv.org/abs/2012.12877) |
| Swin | Z. Liu et al., "Swin Transformer", ICCV 2021 | [arXiv:2103.14030](https://arxiv.org/abs/2103.14030) |
| CLIP | A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision", ICML 2021 | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) |
| SigLIP | X. Zhai et al., "Sigmoid Loss for Language Image Pre-Training", ICCV 2023 | [arXiv:2303.15343](https://arxiv.org/abs/2303.15343) |
| BLIP-2 | J. Li et al., ICML 2023 | [arXiv:2301.12597](https://arxiv.org/abs/2301.12597) |
| LLaVA | H. Liu et al., "Visual Instruction Tuning", NeurIPS 2023 | [arXiv:2304.08485](https://arxiv.org/abs/2304.08485) |

## 3D vision

| Method | Paper | Source |
|--------|-------|--------|
| NeRF | B. Mildenhall et al., ECCV 2020 | [arXiv:2003.08934](https://arxiv.org/abs/2003.08934) |
| 3D Gaussian Splatting | B. Kerbl et al., SIGGRAPH 2023 | [arXiv:2308.04079](https://arxiv.org/abs/2308.04079) |

## Efficient AI

| Method | Paper | Source |
|--------|-------|--------|
| LoRA | E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) |
| QLoRA | T. Dettmers et al., NeurIPS 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) |
