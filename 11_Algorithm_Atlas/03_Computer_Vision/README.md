# Computer Vision algorithms

| Algorithm | In one line |
|---|---|
| [Thresholding (Otsu)](thresholding/README.md) | Turns a grey image into black and white by picking one brightness cut-off, chosen automatically by Otsu's method. |
| [Histogram Equalization](histogram_equalization/README.md) | Stretches a dull, low-contrast image so its brightness values use the full range. |
| [Edge Detection (Sobel, Canny)](edge_detection/README.md) | Finds the places where brightness changes quickly: the outlines of objects. |
| [Harris Corner Detection](harris_corners/README.md) | Finds points where brightness changes in two directions: corners that can be found again in another photo. |
| [Hough Transform](hough_transform/README.md) | Finds straight lines by letting every edge pixel vote for all the lines that could pass through it. |
| [Object Detection and IoU](object_detection/README.md) | Finds each object as a labelled box; IoU measures how well a predicted box matches the true one. |
| [Non-Maximum Suppression (NMS)](nms/README.md) | Removes duplicate boxes: keep the most confident one, drop the others that overlap it too much. |
| [Image Segmentation (Dice, IoU)](segmentation/README.md) | Gives every pixel a label, so the output is an exact outline instead of a box. |
| [Vision Transformer (ViT)](vision_transformer/README.md) | Cuts the image into patches, treats them like words, and runs a transformer over them. |
| [Data Augmentation](data_augmentation/README.md) | Makes new training images from old ones (flip, crop, rotate, recolour) while keeping the label. |

[All algorithms](../README.md)
