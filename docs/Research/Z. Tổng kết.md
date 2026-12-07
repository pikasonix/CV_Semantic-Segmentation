### Thời gian thực hiện

### Môi trường
- Python + PyTorch
- Phần cứng: Google Colab + Kaggle
- 




---
## Cấu trúc báo cáo gửi giảng viên và chuẩn bị vấn đáp

### 1. Dàn ý báo cáo 8 chương thể hiện mạch logic nghiên cứu

|**Chương**|**Nội dung cốt lõi thể hiện mạch logic**|**Biểu đồ, bảng & hình minh họa nên có**|
|---|---|---|
|**1. Đặt vấn đề & Mục tiêu**|Định nghĩa bài toán phân vùng; ứng dụng thực tiễn; đặt rõ câu hỏi nghiên cứu (đánh đổi CNN vs. Transformer trong giới hạn phần cứng) và phạm vi đồ án.|Hình minh họa 4 bài toán phân vùng (Semantic / Instance / Panoptic / Promptable) + sơ đồ mục tiêu nghiên cứu.|
|**2. Tổng quan nghiên cứu**|Khảo sát tiến hóa từ xử lý ảnh cổ điển (Otsu, Watershed, GrabCut, DenseCRF) đến FCN, U-Net, DeepLab, Mask R-CNN, Transformer (SegFormer, Mask2Former) và Foundation Models (SAM 1–3), chỉ rõ nút thắt mỗi mốc giải quyết.|Bảng dòng thời gian tiến hóa + Bảng so sánh 7 họ mô hình ứng viên kèm nguồn và điều kiện đo.|
|**3. Lý do chọn mô hình & Cơ sở lý thuyết**|Biện luận lựa chọn Semantic Segmentation + VOC 2012 + SegFormer-B2 (đối chứng U-Net, DeepLabv3+). Trình bày sâu toán học và cơ chế MiT (Overlapped Patch Merging, Efficient SA, Mix-FFN) cùng All-MLP Decoder; so sánh ERF với ASPP.|Sơ đồ kiến trúc so sánh 3 họ mô hình (U-Net, DeepLabv3+, SegFormer) + bảng thông số 4 tầng của MiT-B0..B2.|
|**4. Tập dữ liệu & Pipeline xử lý ảnh**|Thống kê PASCAL VOC 2012 (+ SBD): số ảnh, phân bố tần suất pixel 21 lớp (chứng minh nền ~75% và mất cân bằng lớp), quy ước nhãn biên `255`. Chi tiết tiền xử lý, augmentation (`Albumentations`) và hậu xử lý.|Biểu đồ cột tỉ lệ pixel 21 lớp (thang log) + lưới ảnh minh họa trước/sau augmentation (ảnh và mask đi kèm, làm rõ vùng đệm `255`).|
|**5. Thiết lập thực nghiệm**|Môi trường phần cứng (GPU T4, PyTorch, FP16 AMP), hàm mất mát `CE + Dice`, siêu tham số và differential LR, cách tính mIoU qua Global Confusion Matrix và quy trình đo tốc độ bằng CUDA Events.|Bảng tổng hợp siêu tham số của 4 mô hình + Bảng công thức và vai trò các thước đo đánh giá.|
|**6. Kết quả thực nghiệm & Benchmark**|Trình bày kết quả 4 mô hình chính, đường cong học, kết quả 5 thí nghiệm Ablation có kiểm soát, và đối chiếu trung thực với số liệu bài báo gốc.|Đường cong Train/Val Loss & Val mIoU theo epoch; **Bảng Benchmark tổng hợp** (mIoU, Dice, PA, Params, GFLOPs, FPS, VRAM); **Biểu đồ Pareto mIoU vs. FPS/Params**; **Bảng 5 Ablation**.|
|**7. Phân tích lỗi, Thảo luận & Demo**|Phân tích định lượng và định tính 4 dạng lỗi (ranh giới, vật nhỏ, nhầm lớp, mất cân bằng) liên hệ trực tiếp về cấu trúc mạng; giới thiệu kiến trúc và kết quả chạy thực tế ứng dụng Gradio Demo.|**Biểu đồ Per-Class IoU (21 lớp)**; **Ma trận nhầm lẫn 21×21**; Lưới trực quan 5 cột + Error Map; **Top-6 Failure Cases**; Ảnh chụp giao diện Gradio Demo.|
|**8. Kết luận, Hạn chế & Hướng phát triển**|Tóm tắt phát hiện rút ra; nêu thẳng hạn chế (không tách cá thể chồng lấp, độ phân giải đầu ra H/4, tập lớp đóng); đề xuất mở rộng (Knowledge Distillation B2 → B0, Boundary Loss / PointRend, tích hợp SAM 2/3 mở rộng từ vựng mở).|Bảng tổng kết đóng góp vs. hạn chế và hướng phát triển tiếp theo.|

### 2. Câu hỏi vấn đáp thường gặp và hướng trả lời trọng tâm

1. **Giảng viên hỏi**: _"Vì sao em chọn Semantic Segmentation và SegFormer mà không làm SAM 2 / SAM 3 hoặc YOLO-seg?"_ **Hướng trả lời**: Phân biệt đúng bản chất tác vụ: SAM 1/2 là mô hình _promptable class-agnostic_ (cần gợi ý vị trí, không tự gắn nhãn 21 lớp đóng), còn SAM 3 nặng 848M tham số và có giới hạn giấy phép/môi trường vượt tầm fine-tune trên T4 miễn phí. YOLO-seg thiên về tách cá thể thời gian thực (bỏ qua vùng nền _stuff_) và dễ biến thành hộp đen. SegFormer-B2 (27.5M) nằm trên đường biên hiệu quả cao nhất cho phân vùng ngữ nghĩa toàn ảnh, đồng thời cho phép đối chứng trực diện cơ chế Self-Attention toàn cục với ASPP của DeepLabv3+ và skip-connection của U-Net.
    
2. **Giảng viên hỏi**: _"SegFormer bỏ Positional Encoding thì bằng cách nào mô hình biết vị trí không gian của từng điểm ảnh?"_ **Hướng trả lời**: Khối **Mix-FFN** của SegFormer chèn một lớp tích chập 3×3 có zero-padding giữa hai lớp MLP. Hiệu ứng đệm số 0 quanh biên bản đồ đặc trưng tự động rò rỉ thông tin vị trí vào mạng mà không cần bảng mã hóa vị trí cố định, nhờ đó khi thay đổi kích thước ảnh suy luận mô hình tránh được sụt giảm mạnh (chỉ giảm 0.7 điểm mIoU so với 3.3 điểm khi dùng PE cố định trên Cityscapes).
    
3. **Giảng viên hỏi**: _"Tại sao Pixel Accuracy cao trên 90% mà mIoU chỉ khoảng 75%–80%?"_ **Hướng trả lời**: Đây là hệ quả tự nhiên của mất cân bằng lớp. Trên PASCAL VOC 2012, riêng lớp `background` chiếm khoảng 3/4 số điểm ảnh. Pixel Accuracy tính gộp toàn cục nên bị chi phối bởi lớp nền, trong khi mIoU lấy trung bình trọng số bằng nhau trên cả 21 lớp (`macro`), nên những lớp ít pixel và khó như `chair`, `bicycle`, `potted plant` kéo mIoU xuống thấp hơn nhiều.
    
4. **Giảng viên hỏi**: _"Bài báo gốc DeepLabv3+ đạt tới 89.0% mIoU trên VOC 2012, tại sao kết quả của em thấp hơn khoảng 10 điểm?"_ **Hướng trả lời**: Chỉ rõ sự khác biệt điều kiện đo: mốc 89.0% của Chen và cộng sự (ECCV 2018) dùng xương sống Xception-65, tiền huấn luyện phân vùng trên cả MS COCO và tập nội bộ JFT-300M, kết hợp suy luận đa tỉ lệ + lật ảnh. Khi loại bỏ COCO/JFT và huấn luyện đơn tỉ lệ chỉ từ ImageNet-1K bằng ResNet-101, chính Bảng 1 của bài báo gốc đạt tối đa 78.21% trên VOC val (và bản tái hiện đơn GPU PyTorch `VainF` cho ResNet-50 ở 513×513, OS=16 đạt 77.2%). Kết quả của em khớp với chuẩn tái hiện đơn GPU ImageNet-1K.
    
5. **Giảng viên hỏi**: _"Em tính mIoU trên tập validation như thế nào để tránh lỗi chia 0/0 khi một ảnh chỉ có 1–2 lớp?"_ **Hướng trả lời**: Em không tính IoU từng ảnh rồi chia trung bình vì cách đó làm sai lệch thống kê đối với lớp vắng mặt. Em tích lũy một **ma trận nhầm lẫn toàn cục 21×21** trên toàn bộ 1,449 ảnh validation (bỏ qua mọi pixel có nhãn thực bằng `255`), sau đó mới tính IoU từng lớp và trung bình 21 lớp bằng `MulticlassJaccardIndex` của `torchmetrics`.
    
6. **Giảng viên hỏi**: _"Tại sao resize mặt nạ phải dùng nearest-neighbor và tại sao không dùng lật dọc (`VerticalFlip`)?"_ **Hướng trả lời**: Mặt nạ lưu chỉ số lớp rời rạc (`0..20` và `255`), không phải tín hiệu cường độ sáng liên tục; nội suy bilinear sẽ tạo ra các giá trị số nguyên giả nằm giữa hai lớp kề nhau. Lật dọc bị loại vì ảnh đời thường tuân theo hướng trọng lực (bầu trời phía trên, mặt đất phía dưới), khác với ảnh hiển vi hay nội soi vốn bất biến góc xoay.
    
7. **Giảng viên hỏi**: _"Tại sao DeepLabv3+ kén batch size nhỏ hơn SegFormer?"_ **Hướng trả lời**: DeepLabv3+ dựa vào **Batch Normalization** trong xương sống ResNet và khối ASPP, vốn ước lượng trung bình và phương sai dọc theo chiều batch nên dễ nhiễu thống kê khi batch chỉ còn 2–4 ảnh. Ngược lại, các khối Transformer trong SegFormer chuẩn hóa độc lập trên từng mẫu ảnh (LayerNorm) nên giữ ổn định ngay cả ở batch nhỏ.
    
8. **Giảng viên hỏi**: _"Nguyên nhân nào khiến mô hình vẫn làm mờ nan hoa xe đạp hay chân ghế, và hướng khắc phục là gì?"_ **Hướng trả lời**: Cả DeepLabv3+ (chốt ở output stride 4) lẫn All-MLP Decoder của SegFormer (dự đoán ở H/4 × W/4 rồi nội suy song tuyến 4×) đều làm suy hao chi tiết tần số cao chỉ rộng vài pixel. Hướng khắc phục là tăng độ phân giải đầu vào, thêm hàm mất mát phạt lỗi biên (_Boundary-weighted Dice_ / _InverseForm_) hoặc gắn mô-đun tinh chỉnh điểm ranh giới như **PointRend**.
    

## H. Lộ trình thực hiện theo tuần và quản trị rủi ro

### 1. Kế hoạch thực hiện 5 tuần (linh hoạt 4–6 tuần)

Khuyến nghị dùng Kaggle Notebooks (GPU T4×2, hạn mức công bố ~30 giờ/tuần, tối đa 12 giờ/phiên, hỗ trợ chạy nền _Save & Run All_) làm môi trường huấn luyện chính và **Google Colab (T4)** để debug nhanh và mở Demo tương tác. Nếu quỹ thời gian chỉ có 4 tuần, gộp Tuần 1–2 thành 1.5 tuần và rút gọn còn 3 ablation trọng tâm; nếu có 6 tuần, dành Tuần 6 thử tinh chỉnh 5 epoch cuối trên VOC gốc hoặc chạy đối chứng zero-shot SAM 2.1. (_Ngân sách giờ GPU dưới đây là ước lượng lập kế hoạch nằm gọn trong hạn mức miễn phí hàng tuần._)

|**Tuần**|**Mục tiêu & Đầu ra bàn giao (Deliverables)**|**Ngân sách GPU ước lượng**|
|---|---|---|
|**Tuần 1: Dữ liệu & Kiểm chứng pipeline**|Chốt đề cương; tải PASCAL VOC 2012 + SBD từ mirror Kaggle/HF; viết `Dataset`, pipeline `Albumentations`, kiểm tra trực quan 20 cặp ảnh–mask xác nhận nhãn `0..20` và `255` nguyên vẹn; viết module Global Confusion Matrix (`torchmetrics`) kèm unit test kiểm chứng; hoàn thành nháp Chương 1–2.|~2–3 giờ (chủ yếu CPU + test sanity check 2 epoch).|
|**Tuần 2: Huấn luyện hai Baseline CNN**|Huấn luyện hoàn chỉnh **U-Net (ResNet-34)** và **DeepLabv3+ (ResNet-50, OS=16)** trên VOC+SBD (512×512, FP16, CE+Dice); lưu log và checkpoint tốt nhất; đối chiếu mIoU DeepLabv3+ R50 với mốc tái hiện 1-GPU (~77.2%) để xác nhận pipeline không có lỗi ẩn.|~5–7 giờ GPU Kaggle T4×2.|
|**Tuần 3: Mô hình chính SegFormer & Benchmark tốc độ**|Huấn luyện **SegFormer-B0** (3.8M), **SegFormer-B1** (13.7M) và mô hình chính **SegFormer-B2** (27.5M) với AdamW và differential LR; đo tốc độ/độ trễ chuẩn CUDA Events (FP32 & FP16), GFLOPs và Peak VRAM cho toàn bộ mô hình.|~6–8 giờ GPU Kaggle T4×2.|
|**Tuần 4: Ablation Study & Phân tích lỗi**|Thực hiện 4 phép ablation còn lại có kiểm soát (Loss, Augmentation, Độ phân giải 256/384/512, Hậu xử lý TTA + lọc vùng nhỏ); xuất toàn bộ biểu đồ Per-Class IoU, Confusion Matrix 21×21, Error Map và phân tích Top-6 Failure Cases.|~6–8 giờ GPU Kaggle T4×2.|
|**Tuần 5: Ứng dụng Demo & Hoàn thiện báo cáo**|Xây ứng dụng **Gradio (`gr.Blocks`)** hai tab; xuất bản ONNX dự phòng chạy offline trên laptop và chuẩn bị triển khai Colab `share=True` / HF ZeroGPU; hoàn tất báo cáo 8 chương, rà soát nguồn dẫn và luyện vấn đáp 8 câu hỏi trọng tâm.|~2–3 giờ (kiểm thử & chạy Demo).|

### 2. Ma trận rủi ro chính và biện pháp giảm thiểu

|**Rủi ro**|**Dấu hiệu nhận biết**|**Biện pháp phòng ngừa và xử lý**|
|---|---|---|
|**Thiếu bộ nhớ VRAM (CUDA OOM)**|Thông báo `CUDA out of memory` khi chạy 512×512 với DeepLabv3+ hoặc SegFormer-B2.|Bật FP16 AMP (`torch.amp.autocast('cuda', dtype=torch.float16)`) + `GradScaler`; hạ `batch_size` xuống 8 (hoặc 4 cho SegFormer) kèm tích lũy gradient giữ effective batch = 16; gọi `torch.cuda.empty_cache()` trước vòng validation.|
|**Ngắt phiên Colab / Cạn hạn mức GPU**|Colab free cắt kết nối khi nhàn rỗi hoặc siết hạn mức động; mất tệp trên ổ đĩa tạm.|Huấn luyện dài trên **Kaggle T4×2** (hạn mức ~30 giờ/tuần, chế độ _Save & Run All_ chạy nền kể cả khi tắt tab); lưu checkpoint đầy đủ (`model + optimizer + scheduler + epoch`) mỗi 5 epoch ra thư mục bền vững để nối lại ngay.|
|**Lỗi âm thầm về nhãn & Metric**|mIoU thấp bất thường (<30%) hoặc NaN dù loss giảm; nhãn xuất hiện giá trị ngoài `0..20, 255`.|Kiểm tra `torch.unique(mask)` sau DataLoader ngay Tuần 1; bắt buộc `nearest-neighbor` cho mask; đặt `do_reduce_labels=False` cho SegFormer trên VOC; kiểm tra hàm tính mIoU bằng dữ liệu giả biết trước đáp án và dùng Global Confusion Matrix (`ignore_index=255`).|
|**Overfitting & Huấn luyện kéo dài**|`train_loss` giảm sâu nhưng `val_mIoU` chững lại sớm (đặc biệt nếu chỉ dùng 1,464 ảnh VOC gốc).|Dùng bản mở rộng **VOC+SBD (10,582 ảnh)**; bật đủ `RandomScale (0.5–2.0)` + `ColorJitter` + `weight_decay=0.01`; đặt Early Stopping (patience 8–10 epoch) theo `val_mIoU`; thử nghiệm nhanh trên SegFormer-B0 trước khi chạy B2.|
|**Lỗi tải tập dữ liệu PASCAL VOC**|`torchvision.datasets.VOCSegmentation(download=True)` lỗi hoặc treo do máy chủ Oxford (`host.robots.ox.ac.uk`) gián đoạn.|Gắn trực tiếp bộ VOC 2012 + SBD có sẵn trên Kaggle Datasets (một cú click trong Kaggle Notebook) hoặc mirror Hugging Face Hub và ghi rõ nguồn trong tài liệu dự án.|

## Tóm tắt khuyến nghị

1. **Bài toán & Dữ liệu**: Chốt **Semantic Segmentation** trên **PASCAL VOC 2012 + SBD (10,582 train / 1,449 val, 21 lớp + `ignore=255`)** — vừa sức GPU miễn phí 4–6 tuần, giàu chiều sâu xử lý ảnh và demo đời thực đẹp _(phương án rút gọn nhanh nếu gấp 4 tuần: CamVid 11 lớp)_.
    
2. **Hệ mô hình**: Lấy **SegFormer-B2 (27.5M)** làm trọng tâm, đối chứng công bằng trên cùng pipeline với **DeepLabv3+ (ResNet-50, OS=16)**, **U-Net (ResNet-34)** và bản nhẹ **SegFormer-B0 (3.8M)** để tạo mạch đối lập CNN vs. Transformer sắc nét.
    
3. **Hạ tầng tối ưu 2026**: Huấn luyện chính trên **Kaggle T4×2** (~30 giờ/tuần, chạy nền, FP16 AMP) kết hợp **Colab T4** để thử nghiệm nhanh và mở Demo trực tiếp.
    
4. **Xử lý ảnh & Loss**: Dùng `Albumentations` (`RandomScale 0.5–2.0`, `RandomCrop 512`, `H-Flip`, `ColorJitter`; mask bắt buộc dùng `nearest-neighbor`, không dùng `VerticalFlip`), hàm loss **CE + Dice** loại bỏ `255`, và hậu xử lý TTA + lọc nhiễu vùng nhỏ.
    
5. **Kỳ vọng trung thực**: Dùng mốc tái hiện 1-GPU đã kiểm chứng (**77.2% mIoU** của DeepLabv3+ R50 513×513 từ ImageNet-1K) làm neo kiểm tra; giải thích rõ khoảng cách ~10–12 điểm so với mốc 89.0% bài báo gốc đến từ COCO/JFT, Xception và đa tỉ lệ.
    
6. **Chuẩn đánh giá**: Tính mIoU bằng **Global Confusion Matrix** (`torchmetrics`, `ignore_index=255`) và đo FPS/latency bằng **`torch.cuda.Event` + `torch.cuda.synchronize()`** sau warm-up.
    
7. **Ablation & Phân tích lỗi**: Chạy 5 ablation thay đổi từng biến một (Loss, Augmentation, Resolution, Backbone, Post-processing) kèm Per-Class IoU, Confusion Matrix 21×21, Error Map và Top-6 Failure Cases.
    
8. **Ứng dụng Demo**: Xây bằng **Gradio (`gr.Blocks`)** hai tab (đơn mô hình + so sánh song song 3 mô hình); bảo vệ qua Colab `share=True`, đăng cố định qua HF Spaces ZeroGPU (lưu ý chính sách 2026) và luôn giữ sẵn bản **ONNX offline** dự phòng trên laptop.
    

## Danh sách tài liệu tham khảo đầy đủ

### 1. Bài báo nền tảng và phương pháp phân vùng

1. **Otsu, N. (1979).** _A Threshold Selection Method from Gray-Level Histograms._ IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66. DOI: `10.1109/TSMC.1979.4310076`.
    
2. **Beucher, S., & Lantuéjoul, C. (1979).** _Use of Watersheds in Contour Detection._ Proceedings of the International Workshop on Image Processing: Real-Time Edge and Motion Detection/Estimation, Rennes, France.
    
3. **Meyer, F. (1994).** _Topographic Distance and Watershed Lines._ Signal Processing, 38(1), 113–125.
    
4. **Comaniciu, D., & Meer, P. (2002).** _Mean Shift: A Robust Approach Toward Feature Space Analysis._ IEEE TPAMI, 24(5), 603–619.
    
5. **Rother, C., Kolmogorov, V., & Blake, A. (2004).** _"GrabCut": Interactive Foreground Extraction Using Iterated Graph Cuts._ ACM Transactions on Graphics (TOG), 23(3), 309–314.
    
6. **Krähenbühl, P., & Koltun, V. (2011).** _Efficient Inference in Fully Connected CRFs with Gaussian Edge Potentials._ Advances in Neural Information Processing Systems (NIPS 2011), 24. (`https://arxiv.org/abs/1210.5644`).
    
7. **Achanta, R., Shaji, A., Smith, K., et al. (2012).** _SLIC Superpixels Compared to State-of-the-Art Superpixel Methods._ IEEE TPAMI, 34(11), 2274–2282.
    
8. **Long, J., Shelhamer, E., & Darrell, T. (2015 / 2016).** _Fully Convolutional Networks for Semantic Segmentation._ IEEE CVPR 2015, 3431–3440 (`https://arxiv.org/abs/1411.4038`); mở rộng tại IEEE TPAMI 2016 (`DOI:10.1109/TPAMI.2016.2572683`; `https://arxiv.org/pdf/1605.06211`; `https://github.com/shelhamer/fcn.berkeleyvision.org`).
    
9. **Ronneberger, O., Fischer, P., & Brox, T. (2015).** _U-Net: Convolutional Networks for Biomedical Image Segmentation._ MICCAI 2015. (`https://arxiv.org/abs/1505.04597`).
    
10. **Milletari, F., Navab, N., & Ahmadi, S. A. (2016).** _V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation._
    
11. **Badrinarayanan, V., Kendall, A., & Cipolla, R. (2017).** _SegNet: A Deep Convolutional Encoder-Decoder Architecture for Image Segmentation._ IEEE TPAMI, Vol. 39, No. 12, p. 2481.
    
12. **Chen, L.-C., Papandreou, G., Kokkinos, I., et al. (2015 / 2017).** _Semantic Image Segmentation with Deep Convolutional Nets and Fully Connected CRFs_ (ICLR 2015, `arXiv:1412.7062`) & _DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs_ (`https://arxiv.org/abs/1606.00915`).
    
13. **Chen, L.-C., Papandreou, G., Schroff, F., & Adam, H. (2017).** _Rethinking Atrous Convolution for Semantic Image Segmentation (DeepLabv3)._ (`https://arxiv.org/abs/1706.05587`).
    
14. **Chen, L.-C., et al. (2018).** _Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation (DeepLabv3+)._ ECCV 2018. (`https://arxiv.org/abs/1802.02611`; `https://github.com/tensorflow/models/tree/master/research/deeplab`).
    
15. **He, K., Gkioxari, G., Dollár, P., & Girshick, R. (2017).** _Mask R-CNN._ IEEE ICCV 2017 (Best Paper / Marr Prize), 2980–2988. (`https://arxiv.org/abs/1703.06870`).
    
16. **Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).** _Focal Loss for Dense Object Detection._ IEEE ICCV 2017.
    
17. **Berman, M., Triki, A. R., & Blaschko, M. B.** _The Lovász-Softmax Loss: A Tractable Surrogate for the Optimization of the Intersection-Over-Union Measure in Neural Networks._
    
18. **Kirillov, A., He, K., Girshick, R., Rother, C., & Dollár, P. (2019).** _Panoptic Segmentation._ IEEE CVPR 2019. (`https://arxiv.org/abs/1801.00868`).
    
19. **Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021).** _SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers._ NeurIPS 2021. (`https://arxiv.org/abs/2105.15203`; `https://github.com/NVlabs/SegFormer`).
    
20. **Cheng, B., Misra, I., Schwing, A. G., Kirillov, A., & Girdhar, R. (2022).** _Masked-Attention Mask Transformer for Universal Image Segmentation (Mask2Former)._ IEEE CVPR 2022, 1290–1299. (`https://arxiv.org/abs/2112.01527`; `https://github.com/facebookresearch/mask2former`).
    
21. **Jain, et al. (2023).** _OneFormer: One Transformer to Rule Universal Image Segmentation._ IEEE CVPR 2023.
    
22. **Kirillov, A., et al. (2023).** _Segment Anything (SAM)._ IEEE ICCV 2023, 4015–4026. (`https://arxiv.org/abs/2304.02643`).
    
23. **Ravi, N., et al. (2024).** _SAM 2: Segment Anything in Images and Videos._ (`https://arxiv.org/abs/2408.00714`; `https://github.com/facebookresearch/sam2`).
    
24. **SAM2-UNet (2024).** _SAM2-UNet: Adapting SAM 2 Hiera Backbone to U-Shaped Segmentation._ (`https://arxiv.org/html/2408.08870`).
    
25. **Carion, N., Gustafson, L., Hu, Y.-T., Debnath, S., Hu, R., et al. (2025 / 2026).** _SAM 3: Segment Anything with Concepts._ (`https://arxiv.org/abs/2511.16719`; `https://github.com/facebookresearch/sam3`).
    
26. **Ultralytics (2025–2026).** _Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models_ & _Official YOLO Segmentation Benchmarks (YOLOv8 / YOLO11 / YOLO26)._ (`https://arxiv.org/html/2606.03748v1`; `https://arxiv.org/html/2509.25164v4`; `https://docs.ultralytics.com/tasks/segment`; `https://github.com/ultralytics/ultralytics`).
    

### 2. Bài báo tập dữ liệu công khai và benchmark đối chứng

27. **Brostow, G. J., Fauqueur, J., & Cipolla, R. (2009).** _Semantic Object Classes in Video: A High-Definition Ground Truth Database (CamVid)._ Pattern Recognition Letters, 30(2), 88–97.
    
28. **Hariharan, B., Arbeláez, P., Bourdev, L., Maji, S., & Malik, J. (2011).** _Semantic Contours from Inverse Detectors (SBD)._ IEEE ICCV 2011.
    
29. **Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012).** _Cats and Dogs (Oxford-IIIT Pet Dataset)._ IEEE CVPR 2012, 3498–3505. (`https://www.robots.ox.ac.uk/~vgg/data/pets/`).
    
30. **Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014).** _Microsoft COCO: Common Objects in Context._ ECCV 2014 (`https://arxiv.org/abs/1405.0312`).
    
31. **Everingham, M., Eslami, S. M. A., Van Gool, L., Williams, C. K. I., Winn, J., & Zisserman, A. (2015).** _The PASCAL Visual Object Classes Challenge: A Retrospective._ International Journal of Computer Vision (IJCV), 111(1), 98–136.
    
32. **Cordts, M., Omran, M., Ramos, S., et al. (2016).** _The Cityscapes Dataset for Semantic Urban Scene Understanding._ IEEE CVPR 2016 (`https://www.cityscapes-dataset.com/license/`).
    
33. **Zhou, B., Zhao, H., Puig, X., Fidler, S., Barriuso, A., & Torralba, A. (2017).** _Scene Parsing Through ADE20K Dataset._ IEEE CVPR 2017, 633–641. (`https://github.com/CSAILVision/ADE20K`).
    
34. **Celebi, E., Dusza, S., Gutman, D., Helba, B., Kalloo, A., Liopyris, K., Marchetti, M., Kittler, H., & Halpern, A. (2018).** _Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC)._ (`https://arxiv.org/abs/1902.03368`; `https://challenge.isic-archive.com/landing/2018/45/`).
    
35. **Jha, D., Smedsrud, P. H., Riegler, M. A., Halvorsen, P., de Lange, T., Johansen, D., & Johansen, H. D. (2020).** _Kvasir-SEG: A Segmented Polyp Dataset._ MultiMedia Modeling (MMM 2020), 451–462. (`https://datasets.simula.no/kvasir-seg/`; `https://github.com/DebeshJha/Kvasir-SEG`).
    
36. **HarDNet-MSEG (2021).** _HarDNet-MSEG: A Simple Encoder-Decoder Polyp Segmentation Neural Network that Achieves over 0.9 Mean Dice and 86 FPS._ (`https://arxiv.org/abs/2101.07172`).
    
37. **MDPI Electronics (2026).** _SA-DeepLab & Inference Latency / Peak GPU Memory Benchmark (DeepLabv3+ vs. SegFormer-B5 on VOC 2012 & Cityscapes)._ (`https://www.mdpi.com/2079-9292/15/17/3888`).
    

### 3. Thư viện mã nguồn mở, tài liệu chính thức và nguồn tổng hợp kỹ thuật

38. **Buslaev, A., Iglovikov, V. I., Khvedchenya, E., Parinov, A., Druzhinin, M., & Kalinin, A. A. (2020).** _Albumentations: Fast and Flexible Image Augmentations._ Information, 11(2), 125. DOI: `10.3390/info11020125`.
    
39. **PyTorch & Torchvision Official Documentation.** _CUDA Semantics (`torch.cuda.Event`), `maskrcnn_resnet50_fpn(_v2)`, `deeplabv3_resnet50/101/mobilenet_v3_large`, `OxfordIIITPet`, và issue tải VOCSegmentation._ (`https://docs.pytorch.org/docs/stable/notes/cuda.html`; `https://github.com/pytorch/vision`).
    
40. **Segmentation Models PyTorch (`smp`).** _Qubvel-org Official Repository & Documentation._ (`https://github.com/qubvel-org/segmentation_models.pytorch`; `https://smp.readthedocs.io/en/latest/models.html`).
    
41. **Hugging Face Official Documentation.** _SegFormer, Mask2Former, SAM 2 & Spaces Overview._ (`https://huggingface.co/docs/transformers/model_doc/segformer`; `https://huggingface.co/docs/transformers/model_doc/mask2former`; `https://huggingface.co/docs/hub/spaces-overview`).
    
42. **OpenMMLab MMSegmentation.** _Open Source Semantic Segmentation Toolbox._ (`https://github.com/open-mmlab/mmsegmentation`).
    
43. **VainF/DeepLabV3Plus-Pytorch.** _Pretrained DeepLabv3 and DeepLabv3+ for PASCAL VOC & Cityscapes_ (kho tái hiện đơn GPU cộng đồng). (`https://github.com/VainF/DeepLabV3Plus-Pytorch`).
    
44. **TorchMetrics Official Documentation (Lightning AI).** _`MulticlassJaccardIndex` & `BinaryJaccardIndex`._ (`https://lightning.ai/docs/torchmetrics/stable/classification/jaccard_index`).
    
45. **Gradio Official Guide, Google Colab FAQ & Kaggle Notebooks Docs.** _Sharing Your App, Colab Resource Limits & Kaggle Notebooks._ (`https://gradio.app/guides/sharing-your-app`; `https://research.google.com/colaboratory/faq.html`; `https://www.kaggle.com/docs/notebooks`).
    
46. **Tài liệu tổng hợp / blog kỹ thuật tham khảo bổ sung (đã ghi rõ trong văn bản):** Sik-Ho Tsang (Medium, tổng hợp DeepLabv3+ Table 3); VitaVision Atlas (tổng hợp SegFormer Table 1c); ReviewRamble (tổng hợp SAM 3 dẫn số liệu Meta); Fastero, Stork AI, SnapDeploy & MainstreetProfile (tổng hợp cập nhật chính sách Kaggle GPU, Hugging Face Spaces & Streamlit Community Cloud năm 2026).