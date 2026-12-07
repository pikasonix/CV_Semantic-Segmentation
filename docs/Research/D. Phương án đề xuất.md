## 1. Lựa chọn phương án và đối chứng

### 1.1. Bảng so sánh phương án khuyến nghị và các phương án bị loại

| **Tiêu chí** | **Phương án khuyến nghị: Semantic Segmentation đa lớp (PASCAL VOC 2012 + SBD)** | **Các phương án đối chứng / bị loại (và lý do)** |
| :--- | :--- | :--- |
| **Bài toán & Dataset** | **Semantic Segmentation** trên **PASCAL VOC 2012 + SBD** (~10,082 train / ~500 internal dev / 1,449 val, 21 lớp). *(Phương án dự phòng nếu thiếu quota: giữ nguyên VOC, cắt bớt nhánh ablation phụ và giảm số epoch).* | **Panoptic Segmentation** (`Mask2Former`) đòi hỏi VRAM lớn và hội tụ quá chậm cho khung 2 tuần. **Instance Segmentation** (`Mask R-CNN`, `YOLO-seg`) tốn chi phí chuyển đổi định dạng dữ liệu giữa hai framework, bỏ qua vùng nền (*stuff*) và dễ biến thành hộp đen. **Promptable Segmentation** (`SAM 1/2/3`) không tự gán nhãn 21 lớp đóng hoặc quá nặng (SAM 3: 848M) và vướng giới hạn giấy phép. Các dataset khác bị loại: `Oxford-IIIT Pet` (chỉ 3 lớp trimap), `CamVid` (701 ảnh, hẹp bối cảnh giao thông), `Kvasir-SEG` (y sinh, ít trực quan ngoài thực tế), `Cityscapes/ADE20K/MS COCO` (quá nặng cho T4 miễn phí trong 2 tuần). |
| **Hệ mô hình đối chứng** | Trọng tâm: **SegFormer-B2** (27.5M). Đối chứng: **DeepLabv3+ (ResNet-50, OS=16)**, **U-Net (ResNet-34)**, **SegFormer-B0** (3.8M) và nhánh đối chứng bộ giải mã **U-Net (MiT-B2)**. | Không chọn các backbone cực nặng (Xception-65, Swin-L, SegFormer-B5) vì dễ OOM và vượt trần 12 giờ/phiên trên T4; không chọn đóng băng toàn bộ encoder vì hiệu năng suy giảm mạnh (~70% so với fine-tune toàn mạng). |
| **Câu hỏi nghiên cứu trung tâm** | Kiến trúc Transformer phân cấp (MiT) và đầu giải mã nhẹ (All-MLP ở `H/4`) cải thiện ngữ cảnh toàn cục, biên vật thể và đánh đổi chính xác–độ trễ ra sao so với CNN kinh điển trên 21 lớp tự nhiên? | Nếu chỉ dùng một họ mô hình hoặc không tách nhánh `U-Net (MiT-B2)` thì không quan sát được tác động của kiến trúc bộ giải mã trên cùng một encoder. |
| **Độ khó & Tiến độ khả thi (2 tuần)** | **Vừa phải – Chuẩn mực**: Thuần PyTorch (`transformers` + `smp` + `albumentations`), dễ tái lập. Nhờ AI agent hỗ trợ viết nhanh mã nguồn (`seg_core/`, script, unit test, Demo `v3`), nút thắt chính chuyển sang **thời gian chạy GPU, kiểm thử tích hợp và độ ổn định runtime** trong đúng **2 tuần**. | Không khả thi để chạy đa framework hoặc quét lưới siêu tham số rộng trong 2 tuần nếu không dùng chung `seg_core/` và không chạy song song tài khoản giữa 2 thành viên. |
| **Rủi ro chính & Điểm nghẽn thực tế** | Tốc độ train trên Kaggle **có thể chậm hơn** Colab (nguy cơ nghẽn CPU/IO); lỗi ngắt phiên, disconnect, idle timeout, hết quota đột ngột hoặc OOM ở cả Kaggle và Colab; rò rỉ dữ liệu SBD↔VOC val; sai mask `void=255` trên `dev`; bẫy tham số `Albumentations`; tràn LFS khi đồng bộ checkpoint. | Rủi ro lớn nhất nếu chạy tuần tự trên 1 tài khoản là kiệt quota/chậm tiến độ; nếu chia nửa cụm Ablation giữa hai nền tảng khác nhau sẽ làm sai lệch điều kiện đối chứng. |
| **Mức độ trực quan Demo** | **Rất cao (5/5)**: Tải bất kỳ ảnh đời thường nào để so sánh trực tiếp 3–4 mô hình và tách nền đối tượng. | Các tập y sinh (`Kvasir-SEG`) hoặc lái xe châu Âu (`CamVid`/`Cityscapes`) kém trực quan khi giảng viên thử ảnh chụp đời thường ngay tại buổi bảo vệ. |

### 1.2. Giải thích lựa chọn phương án khuyến nghị

**Phương án khuyến nghị (Semantic Segmentation trên PASCAL VOC 2012 + SBD: SegFormer-B2 đối chứng DeepLabv3+ R50, U-Net R34 và SegFormer-B0)** là phương án cân bằng nhất giữa chiều sâu học thuật và tính khả thi trong đúng **2 tuần**. Việc loại bỏ Panoptic/Instance Segmentation giúp nhóm không lãng phí quỹ thời gian ngắn cho chuyển đổi định dạng dữ liệu phức tạp hay hội tụ nặng nề trên GPU miễn phí, mà dồn toàn bộ nguồn lực vào phần cốt lõi của đề bài là **hiểu sâu kiến trúc, kiểm soát chặt pipeline xử lý ảnh và phân tích kết quả thực nghiệm**.

Về mặt học thuật, bộ ba **U-Net → DeepLabv3+ → SegFormer** tạo ra tuyến lập luận xuyên suốt về tiến hóa trường tiếp nhận từ tích chập cục bộ sang tích chập giãn nở đa tỉ lệ rồi đến Self-Attention toàn cục. Đồng thời, nhánh đối chứng **U-Net (MiT-B2)** (giữ nguyên encoder MiT-B2 như SegFormer-B2, thay đổi bộ giải mã) giúp đánh giá **tác động của kiến trúc bộ giải mã (All-MLP nhẹ ở độ phân giải `H/4` so với U-Net tích chập đa tầng ở độ phân giải đầy đủ `full-res`) khi cố định cùng encoder MiT-B2**. *(Lưu ý chuẩn xác về phạm vi kết luận: vì `U-Net (MiT-B2)` khác `SegFormer-B2` cả về độ phân giải đầu ra lẫn số lượng tham số ở bộ giải mã, không quy kết đơn giản mọi khác biệt chỉ là "ngữ cảnh toàn cục đến từ encoder hay decoder").*

Về mặt tổ chức và hạ tầng trong **2 tuần**, nhóm gồm **2 thành viên (Thành viên A và Thành viên B)**, **mỗi thành viên tự đăng nhập và vận hành tài khoản Kaggle và Google Colab chính chủ của riêng mình trên thiết bị riêng** (tuân thủ đầy đủ điều khoản sử dụng của Kaggle, chỉ chia sẻ Kaggle Dataset private ở quyền `Viewer` và đồng bộ mã nguồn/checkpoint qua Git + Hugging Face Hub). Nhóm khai thác **chạy song song nhiều tài khoản thành viên ngay từ đầu Tuần 1**, không dồn chạy kiệt một tài khoản rồi mới mở tài khoản khác. Nhờ có **AI agent** hỗ trợ lập trình, tốc độ hoàn thiện `seg_core/`, script train/eval/plot, unit test và khung Demo `v3` rất nhanh; **nút thắt thực sự nằm ở thời gian chạy GPU, kiểm thử tích hợp (smoke test, unit test, kill-and-resume) và rủi ro lỗi/ngắt phiên**. Đặc biệt, **Kaggle có thể train chậm hơn Colab** (do nguy cơ nghẽn CPU/IO hoặc tốc độ thực tế thấp hơn ước lượng lý thuyết) nhưng có `T4×2` và chạy nền bền bỉ qua chế độ **Save & Run All (Commit)**, trong khi cả hai nền tảng đều có thể gặp disconnect, idle timeout, OOM hoặc hết quota đột ngột. Do đó, toàn bộ lịch thực nghiệm phải khóa xong các bài test đường găng trước khi chạy dài, **chạy Smoke Test trên nền tảng chính Kaggle để kiểm tra tính đúng đắn pipeline và `GPU utilization`** (không biến bước này thành benchmark so sánh tốc độ Kaggle vs. Colab), và dự phòng **vùng đệm 25–30% thời gian/quota** cùng phương án cắt giảm ưu tiên rõ ràng.

---

## 2. Thiết kế thực nghiệm chi tiết

### 2.1. Pipeline xử lý ảnh đầu cuối và toàn vẹn dữ liệu

Một đồ án nhấn mạnh xử lý ảnh cần kiểm soát chặt từng biến đổi điểm ảnh xuyên suốt bốn giai đoạn: chuẩn bị dữ liệu, tăng cường dữ liệu, huấn luyện và hậu xử lý.

Ở khâu **chuẩn bị dữ liệu, chống rò rỉ và tách tập kiểm định**, cần đặc biệt lưu ý rằng tập SBD gốc (11,355 ảnh) có chứa nhiều ảnh trùng lặp với tập validation của PASCAL VOC 2012. Do đó, bắt buộc sử dụng danh sách `trainaug` chuẩn (10,582 ảnh đã loại bỏ toàn bộ ảnh val). Ngoài ra, vì tập test của VOC 2012 bị ẩn nhãn, việc dùng 1,449 ảnh VOC val cho cả chọn checkpoint tốt nhất (early stopping), tinh chỉnh ablation lẫn báo cáo điểm cuối cùng sẽ gây thiên lệch lạc quan. Hơn nữa, nhãn SBD có biên đa giác thô hơn và không có dải `void=255` chuẩn 5 px như VOC gốc. Giải pháp chuẩn mực là **tách ~500 ảnh phân tầng (stratified theo lớp) hoàn toàn từ 1,464 ảnh VOC 2012 `train` gốc làm tập `internal dev`**, và **bắt buộc lấy mặt nạ của tập `dev` từ thư mục `SegmentationClass` gốc của VOC 2012** (tuyệt đối không lấy từ gói `SegmentationClassAug` phổ biến vì có thể bị ghi đè bởi mask SBD thiếu dải `void=255`). Tập huấn luyện thực tế còn **~10,082 ảnh** (`train_final`). Ngay từ bước đóng gói dữ liệu, bắt buộc chạy bộ kiểm tra cứng (`assert`):
* `assert len(set(trainaug_ids) & set(voc_val_ids)) == 0`
* `assert len(set(dev_ids) & set(train_final_ids)) == 0`
* `assert len(set(dev_ids) & set(voc_val_ids)) == 0`
* `assert all((mask == 255).any() for mask in dev_masks)` *(xác nhận mọi mask `dev` đều có dải biên `void=255` chuẩn VOC)*.
* **Kiểm chứng nguồn mask trên 964 ảnh VOC `train` gốc (phục vụ Fine-tune 2 giai đoạn):** Không mặc định cho rằng 964 ảnh này trong `SegmentationClassAug` chắc chắn là mask SBD thô (tùy gói tải về, các ảnh trùng VOC có thể đã là mask VOC gốc có `void=255`). Phải chạy lệnh so sánh trực tiếp mask `SegmentationClassAug` với `SegmentationClass` gốc trên đúng 964 ảnh này (đếm số mask có pixel `255` và tỉ lệ pixel khác biệt) để quyết định nhánh thực nghiệm ở Mục 2.3–2.4.

**Nguyên tắc bất di bất dịch:** mọi bước có yếu tố chọn lựa (early stopping, so sánh ablation, chọn ngưỡng lọc thành phần liên thông, đánh giá TTA và DenseCRF tùy chọn) đều thực hiện trên `internal dev`; giữ nguyên **1,449 ảnh VOC 2012 val** làm tập đánh giá độc lập theo kỷ luật chuẩn: **mỗi checkpoint hoàn chỉnh chỉ chấm trên `VOC val` đúng 1 lần; tuyệt đối không dùng kết quả `VOC val` để điều chỉnh ngược siêu tham số hay chọn thêm cấu hình**. Toàn bộ bộ dữ liệu đã kiểm sạch được đóng gói thành một **Kaggle Dataset private** gắn tại `/kaggle/input` và chia sẻ quyền `Viewer` cho thành viên còn lại trong nhóm.

Ở khâu **tiền xử lý**, ảnh RGB được đọc chuẩn 3 kênh còn mặt nạ nhãn PNG phải đọc giữ nguyên chỉ số gốc (không chuyển sang RGB gây hỏng mã lớp), giữ 21 lớp hợp lệ `0..20` và mã biên bỏ qua `255`. Khi thay đổi kích thước, ảnh RGB dùng phép nội suy **bilinear hoặc bicubic**, còn mặt nạ nhãn bắt buộc dùng **nearest-neighbor** — dùng bilinear trên mask sẽ nội suy ra các số nguyên giả nằm giữa nhãn vật thể và `255`, làm hỏng hàm loss. Để tránh lỗi chuẩn hóa hoặc resize hai lần khi dùng kết hợp thư viện, **không sử dụng `SegformerImageProcessor` trong vòng lặp huấn luyện và đánh giá**; thay vào đó dùng duy nhất **`Albumentations`** (chuẩn hóa theo ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) cho toàn bộ các mô hình, đưa thẳng tensor `pixel_values` vào `SegformerForSemanticSegmentation` (không truyền `labels`), sau đó nội suy bilinear logits lên kích thước nhãn và tính hàm loss bên ngoài.

Ở khâu **tăng cường dữ liệu (Data Augmentation)** với `Albumentations`, mọi phép biến đổi hình học được áp đồng bộ lên cả ảnh và mặt nạ (phần đệm rìa của mặt nạ điền giá trị `255` để không tính loss). Với kích thước huấn luyện cơ sở $S \in \{256, 384, 512\}$, đưa cạnh dài ảnh về kích thước cơ sở $S$ (`LongestMaxSize(S)`) trước khi áp dụng thu phóng ngẫu nhiên tỉ lệ `0.5–2.0`, đệm nếu cần (`PadIfNeeded(S, S)`) rồi cắt ngẫu nhiên `S×S` (`RandomCrop(S, S)`) — cách này vừa giữ nguyên tỉ lệ khung hình không làm méo vật thể, vừa bảo đảm các thí nghiệm độ phân giải 256/384/512 giữ cùng tỉ lệ trường nhìn (FOV). Tiếp theo áp dụng lật ngang xác suất 0.5 (`HorizontalFlip`). Điểm cần nhấn mạnh trong báo cáo là **cố ý loại bỏ lật dọc (`VerticalFlip`)** vì ảnh tự nhiên mang tiên nghiệm trọng lực (trời trên, đất dưới, người/xe đứng thẳng). Song song đó, các biến đổi quang trắc chỉ áp lên ảnh RGB (`RandomBrightnessContrast` / `ColorJitter` và làm mờ nhẹ `GaussianBlur`) giúp mô hình thích nghi tốt với điều kiện ánh sáng thực tế trên Demo.

> **Lưu ý kỹ thuật tránh bẫy âm thầm của `Albumentations`:**
> 1. `RandomScale(scale_limit)` cộng lệch 1 vào tham số đầu vào; do đó để thu phóng trong dải `0.5×–2.0×`, **bắt buộc khai báo `scale_limit=(-0.5, 1.0)`** (khai `(0.5, 2.0)` sẽ gây lỗi phóng đại thành `1.5×–3.0×`).
> 2. Tên tham số điền giá trị cho mask trong `PadIfNeeded` thay đổi theo phiên bản (`mask_value=255` ở bản 1.x và `fill_mask=255` ở bản 2.x). Cần kiểm tra đúng phiên bản đã pin và **viết unit test kiểm tra trực tiếp: mọi pixel thuộc vùng pad của mask sau transform phải bằng `255`**.

Ở khâu **huấn luyện trên GPU T4**, bật độ chính xác hỗn hợp **FP16 AMP** (`torch.amp.autocast('cuda', dtype=torch.float16)` cùng `GradScaler`) để giảm tiêu thụ bộ nhớ và tận dụng lõi Tensor Core FP16 gốc của kiến trúc NVIDIA T4 Turing (lưu ý T4 không hỗ trợ phần cứng `bfloat16`). Để đảm bảo ổn định số học dưới FP16, bắt buộc: (1) **ép `logits.float()` (FP32)** trước khi tính Softmax và Dice Loss; (2) áp dụng gradient clipping đúng chuẩn AMP bằng cách gọi **`scaler.unscale_(optimizer)` trước `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`** ngay trước `scaler.step(optimizer)` sau khi tích lũy đủ `accum_steps`; và (3) cài cơ chế phát hiện `NaN` (nếu loss `NaN` kéo dài thì rollback về `last.pt` và giảm learning rate). Kết hợp tích lũy gradient (`batch_size=8` × `accum_steps=2` = effective batch size 16) giúp giữ ổn định cập nhật trọng số trong giới hạn VRAM.

Ở khâu **hậu xử lý (Post-processing)**, tập trung kiểm chứng định lượng **trên tập `internal dev`** hai kỹ thuật xử lý ảnh chính:
1. **Test-Time Augmentation (TTA)**: Lấy trung bình phân bố xác suất softmax giữa ảnh gốc và ảnh lật ngang (có thể mở rộng thêm đa tỉ lệ `0.75×, 1.0×, 1.25×`) trước khi lấy `argmax`.
2. **Lọc thành phần liên thông (Connected-Component Filtering)** bằng `cv2.connectedComponentsWithStats` với quy chuẩn chốt rõ trước khi tinh chỉnh:
   * **Ngưỡng diện tích**: Tính theo **% tổng diện tích ảnh** (ví dụ quét trong $\{0.05\%, 0.1\%, 0.25\%, 0.5\%\}$), không dùng ngưỡng pixel tuyệt đối để bất biến với kích thước ảnh gốc.
   * **Phạm vi áp dụng**: Áp dụng độc lập **theo từng lớp foreground** (`1..20`).
   * **Quy tắc gán lại**: Các pixel thuộc thành phần liên thông bị loại sẽ được **gán lại cho lớp có xác suất softmax cao thứ hai** (lớp này có thể là nền `0` hoặc lớp vật thể bao quanh tùy xác suất). **Chốt đúng một quy tắc này trước khi tune** và không thử luân phiên các quy tắc gán lại trên `dev`, để không thêm một biến chọn lựa nữa; quy tắc này cũng tránh tạo lỗ thủng nền bên trong vật thể khác.
   * **Kiểm chứng tác dụng phụ**: Bắt buộc báo cáo riêng mức thay đổi IoU của nhóm lớp vật thể nhỏ (`bottle`, `bird`) để chứng minh bộ lọc chỉ loại nhiễu mà không xóa nhầm vật thật.

Thử nghiệm đối chứng **DenseCRF** (`pydensecrf`) được xếp vào nhóm **tùy chọn (optional)** do thư viện này thường gặp lỗi biên dịch trên Python mới của Kaggle/Colab; nếu cài đặt thành công, chỉ chạy trên một tập con 200 ảnh lấy từ `internal dev`. Cấu hình hậu xử lý tốt nhất chọn trên `dev` mới được áp dụng lên `VOC val` trong phiên chấm chính thức.

### 2.2. Hàm mất mát (Loss Function) và lý do lựa chọn

Trên PASCAL VOC 2012, lớp nền chiếm khoảng 3/4 tổng số pixel, trong khi các lớp nhỏ như `bottle`, `chair`, `potted plant` chỉ chiếm tỉ lệ rất nhỏ. Các hàm mất mát phổ biến mang những đánh đổi bổ trợ rõ rệt: **Cross-Entropy (CE)** tính độc lập trên từng pixel cho đạo hàm mượt và hội tụ ổn định, nhưng dễ bị lớp nền đa số chi phối; **Dice Loss** (Milletari và cộng sự, 2016) tối ưu trực tiếp độ chồng lấp F1 nên không nhạy với diện tích nền lớn, nhưng dùng đơn lẻ có thể gây mất ổn định đạo hàm khi vắng lớp trong batch và dễ làm "phồng" các đường biên mảnh; **Focal Loss** (Lin và cộng sự, ICCV 2017) dồn trọng số vào các pixel khó, nhưng có thể tạo nhiễu cục bộ tại vùng biên chuyển tiếp; còn **Lovász-Softmax** (Berman và cộng sự) tối ưu trực tiếp hàm thay thế lồi của Jaccard/IoU rất tốt cho cấu trúc toàn cục nhưng nặng tính toán hơn.

Do đó, cấu hình khuyến nghị cho đồ án là **hàm mất mát tổ hợp Cross-Entropy + Multi-class Soft Dice Loss** (đều lọc bỏ hoàn toàn các pixel có nhãn `255`, và **tính toán ở độ chính xác FP32** khi bật AMP):

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(\hat{y}, y;\,\text{ignore}=255) + \lambda \cdot \mathcal{L}_{\text{Dice}}(\text{softmax}(\hat{y}), y;\,\text{ignore}=255)
$$

Với hệ số khởi điểm $\lambda = 0.5$ (được đối chứng trực tiếp với CE thuần và Focal+Dice ở phần ablation), thành phần CE duy trì hiệu chuẩn xác suất và ổn định tối ưu, trong khi thành phần Dice kéo mạnh điểm IoU của nhóm lớp thiểu số.

### 2.3. Siêu tham số khởi điểm và chiến lược fine-tune

Huấn luyện mạng phân vùng từ khởi tạo ngẫu nhiên không khả thi trên tập dữ liệu cỡ vừa, còn đóng băng toàn bộ encoder chỉ huấn luyện đầu phân loại làm suy giảm mạnh hiệu năng (theo thực nghiệm của Long và cộng sự, CVPR 2015 trên kiến trúc FCN, đóng băng biểu diễn chỉ đạt khoảng 70% hiệu năng so với tinh chỉnh toàn mạng). Chiến lược hiệu quả nhất là khởi tạo encoder từ trọng số **ImageNet-1K**, thống nhất tuyệt đối optimizer **AdamW**, lịch **Linear Warmup + Polynomial Decay (`power = 1.0`)** cho toàn bộ các mô hình và áp dụng **tốc độ học phân tầng (differential learning rate)** — đặt learning rate của decoder mới khởi tạo cao gấp 10 lần encoder:

| **Siêu tham số khởi điểm** | **SegFormer (MiT-B0 / B2) & U-Net (MiT-B2)** | **DeepLabv3+ (ResNet-50, OS=16)** | **U-Net (ResNet-34)** |
| :--- | :--- | :--- | :--- |
| **Optimizer** | `AdamW` (betas 0.9, 0.999) | `AdamW` (betas 0.9, 0.999) | `AdamW` (betas 0.9, 0.999) |
| **LR Encoder / Decoder** | `6e-5` / `6e-4` (theo gốc `6e-5`) | `1e-4` / `1e-3` | `1e-4` / `1e-3` |
| **Weight Decay** | `0.01` | `0.01` | `0.01` |
| **LR Scheduler (Thống nhất)** | Linear Warmup 2 ep → Poly (`power = 1.0`) | Linear Warmup 2 ep → Poly (`power = 1.0`) | Linear Warmup 2 ep → Poly (`power = 1.0`) |
| **Effective Batch / Size** | 16 (8×2 accum; giữ ≥ 8/GPU cho `BatchNorm2d` ở decoder) / 512×512 | 16 (8×2 accum; giữ ≥ 8/GPU cho BatchNorm) / 512×512 | 16 (8×2 accum; giữ ≥ 8/GPU cho BatchNorm) / 512×512 |
| **Lịch trình fine-tune** | **40 epoch** cho bảng Benchmark; **30 epoch** đồng nhất cho toàn bộ nhánh Ablation trên B0. | Mở toàn mạng với differential LR đến **40 epoch**. | Mở toàn mạng với differential LR đến **40 epoch**. |

> **Quy tắc xử lý OOM thống nhất:** Vì cả `SegformerDecodeHead` (`transformers`) lẫn bộ giải mã U-Net của `U-Net (MiT-B2)` (`smp`) đều chứa lớp **`BatchNorm2d`**, phải ưu tiên **giữ `batch_size ≥ 8/GPU` cho mọi mô hình**. Nếu gặp OOM, ưu tiên kiểm tra memory leak và giải phóng tensor trung gian / `torch.cuda.empty_cache()` trước vòng `dev`. Chỉ coi việc hạ `4×4` trên `SegFormer-B0/B2` là đường lui cuối cùng và bắt buộc ghi nhận là **sai khác recipe** trong `runs.json` (tuyệt đối không trộn im lặng vào Bảng 1).

Chiến lược **Fine-tune 2 giai đoạn** được **khai báo trước trong khung thực nghiệm** tại Mục 2.4 và áp dụng riêng cho **`SegFormer-B2`**: **`SegFormer-B2 + Fine-tune 2 giai đoạn` luôn khởi tạo từ checkpoint `best.pt` của nhánh `SegFormer-B2` 40 epoch đạt `dev mIoU` cao nhất** (giữa bản nền và `SegFormer-B2 + Best Recipe`), và **ghi cố định `parent_run_id` vào `runs.json` trước khi chạy**. Trên **~964 ảnh VOC 2012 `train` gốc còn lại** (đã loại bỏ hoàn toàn ~500 ảnh `internal dev` để chống rò rỉ), áp dụng **quy tắc rẽ nhánh theo kết quả kiểm chứng mask** ở Mục 2.1:
* **Nếu 2 bộ mask thực sự khác nhau** (mask `SegmentationClassAug` thiếu `void=255` hoặc sai biên so với `SegmentationClass` gốc): giữ nguyên thiết kế 2 run (~1.0 giờ/run trên `Kaggle 1×T4`), cùng `parent_run_id`, cùng 964 ảnh, cùng LR giảm 10 lần (`6e-6` encoder / `6e-5` decoder) và số epoch (5–10 ep):
  1. **Nhánh chính (`SegFormer-B2 + Fine-tune 2 giai đoạn`):** dùng mặt nạ `SegmentationClass` gốc của VOC (có dải `void=255` chuẩn 5 px) để kiểm chứng mức cải thiện độ sắc nét đường biên.
  2. **Run đối chứng cùng nguồn mask:** giữ nguyên đúng nguồn mask `SegmentationClassAug` của giai đoạn train chính, nhằm tách bạch biến nhiễu giữa "train thêm 5–10 epoch LR thấp" và "đổi sang mask VOC chuẩn có dải `void=255`".
* **Nếu 2 bộ mask giống hệt nhau trên 964 ảnh:** không hạ chất lượng mask để ép chạy thí nghiệm; hủy cặp run đối chứng này (hoặc đổi run đối chứng sang 964 ảnh lấy từ phần SBD-only nếu muốn tiếp tục) và cập nhật lại `runs.json`.

Nếu được thực thi, cả hai run Fine-tune 2 giai đoạn đều phải **so sánh trực tiếp với chính `parent_run_id` của nó** (không so với bản `SegFormer-B2` nền 40 epoch nếu `parent_run_id` là bản `Best Recipe`).

### 2.4. Khung Benchmark và Ablation Study

Khung thực nghiệm gồm hai tầng nhằm tách bạch đóng góp của họ kiến trúc và của quy trình xử lý ảnh, đồng thời bảo đảm tính công bằng tuyệt đối khi so sánh:

* **Tầng 1 — Bảng Benchmark chính (Bảng 1) giữa 4 mô hình nền** (40 epoch, **cùng giao thức dữ liệu và cùng recipe nền**: split ~10,082 train / ~500 dev / 1,449 val, `512×512`, cùng optimizer AdamW, Poly scheduler `power=1.0`, cùng bộ augmentation và hàm loss `CE + 0.5×Dice`): **U-Net (ResNet-34)**, **DeepLabv3+ (ResNet-50, OS=16)**, **SegFormer-B0** và **SegFormer-B2**.
  * **Các hàng đăng ký trước bổ sung trong Bảng 1 (không trộn vào hàng nền 40 epoch):**
    * **`U-Net (MiT-B2)` (40 ep, cùng recipe nền)**: Nhánh đối chứng kiến trúc bộ giải mã (cùng encoder MiT-B2 với SegFormer-B2, khác bộ giải mã). Báo cáo như một hàng riêng biệt trong Bảng 1, không trộn vào bảng ablation B0 30 epoch.
    * **`SegFormer-B2 + Best Recipe` (40 ep)**: **Tiêu chí đăng ký trước (2 điều kiện đồng thời):** chỉ chọn cấu hình khác nền và chạy run xác nhận này khi: **(1)** khoảng tin cậy Bootstrap 95% ghép cặp của $\Delta\text{mIoU}$ trên `dev` không chứa 0; **VÀ (2)** mức cải thiện $\Delta\text{mIoU}$ (so với trung bình 3 seed `B0 chuẩn`) **lớn hơn biên độ $(\max - \min)$ của 3 seed `B0 chuẩn`**. Nếu không thỏa đồng thời cả 2 điều kiện, giữ nguyên cấu hình nền và dùng ngay slot `Phiên A2` để chạy sớm `SegFormer-B2 Seed 2`; nếu chạy, tách thành hàng riêng biệt, không thay thế hàng `SegFormer-B2` nền (vì U-Net và DeepLab không được tune tương tự).
    * **`SegFormer-B2 + Fine-tune 2 giai đoạn` & `Run đối chứng cùng nguồn mask` (40 ep + 5–10 ep VOC gốc)**: Hai hàng thí nghiệm đăng ký trước cho **`SegFormer-B2`** (áp dụng khi bước kiểm chứng Mục 2.1 xác nhận 2 bộ mask trên 964 ảnh khác nhau; nếu 2 bộ mask giống hệt nhau thì hủy cặp run đối chứng hoặc chuyển run đối chứng sang 964 ảnh SBD-only và cập nhật `runs.json`). Cả hai cùng khởi tạo từ `best.pt` của nhánh `SegFormer-B2` 40 epoch đạt `dev mIoU` cao nhất (`parent_run_id` ghi cố định vào `runs.json` trước khi chạy), cùng tinh chỉnh 5–10 epoch với LR giảm 10× trên ~964 ảnh VOC `train` gốc còn lại, chấm 1 lần trên `VOC val` thành các hàng riêng biệt và **so sánh trực tiếp với chính `parent_run_id` của mình**.
  * **Thứ tự ưu tiên chạy Seed 2 trong Tuần 2 & quy tắc báo cáo ($n=2$):** Để đánh giá độ ổn định huấn luyện trên các mô hình chính trong quỹ thời gian 2 tuần, chạy thêm Seed 2 theo đúng thứ tự ưu tiên giảm dần: **(1) `SegFormer-B2` → (2) `DeepLabv3+ R50` → (3) `U-Net R34`**. Với các mô hình chỉ chạy 2 seed ($n=2$), **báo cáo cả hai giá trị mIoU riêng lẻ** (hoặc trung bình kèm cặp giá trị), **không tính độ lệch chuẩn mẫu cho $n=2$**.

* **Tầng 2 — Năm phép Ablation có kiểm soát (đồng bộ lịch 30 epoch trên SegFormer-B0)**: Toàn bộ các phép ablation về hàm loss, augmentation và độ phân giải được chạy **cùng lịch 30 epoch trên SegFormer-B0**, **chạy 100% trên cùng một nền tảng thống nhất với phiên bản thư viện pin cứng** (không chia nửa Colab nửa Kaggle) và đối chứng với **1 mốc B0 chuẩn (30 epoch)** riêng biệt (không so chéo với B0 40 epoch của tầng Benchmark). Ngoài ra, chạy thêm **2 random seed phụ** trên mốc B0 chuẩn (30 epoch) để ước lượng phương sai huấn luyện kết hợp cùng Bootstrap CI 95%:

  1. **Ablation hàm mất mát (B0, 30 ep)**: `CE` thuần vs. `CE + Dice (λ=0.5)` vs. `Focal + Dice` (hoặc `Lovász-Softmax`).
  2. **Ablation tăng cường dữ liệu (B0, 30 ep)**: Chỉ `Resize + HorizontalFlip` vs. đầy đủ `Multi-scale (0.5–2.0) + RandomCrop + ColorJitter`.
  3. **Ablation độ phân giải đầu vào (B0, 30 ep)**: `256×256` vs. `384×384` vs. `512×512` (đều upsample logits về kích thước gốc khi chấm mIoU và Trimap mIoU trên `dev`).
  4. **Ablation kiến trúc bộ giải mã (40 ep, cùng recipe nền — báo cáo ở hàng bổ sung Bảng 1)**: Thay vì chỉ dựng đường cong quy mô với `MiT-B1`, ưu tiên chạy nhánh **`U-Net (encoder_name="mit_b2")`** (kiểm tra trước hỗ trợ của bản `smp` đã pin; nếu bản `smp` không hỗ trợ mới quay về `MiT-B1`). Việc so sánh **`U-Net (ResNet-34)` vs. `U-Net (MiT-B2)` vs. `SegFormer-B2`** giúp phân tích **tác động của kiến trúc bộ giải mã (All-MLP nhẹ ở `H/4` so với U-Net tích chập đa tầng `full-res`) khi cố định cùng encoder MiT-B2** (lưu ý hai mô hình vẫn khác độ phân giải đầu ra và số tham số decoder nên không quy kết thuần túy ngữ cảnh toàn cục chỉ cho encoder hay decoder).
  5. **Ablation hậu xử lý (chỉ suy luận trên `dev`)**: `Argmax gốc` vs. `H-Flip TTA` vs. `TTA + Lọc thành phần liên thông` (kèm thử nghiệm DenseCRF tùy chọn trên 200 ảnh `dev`).

### 2.5. Quản lý ngân sách GPU và cơ chế chịu lỗi (Fault Tolerance)

Trong khung dự án **2 tuần**, nhóm gồm 2 thành viên (**Thành viên A** và **Thành viên B**) tự vận hành tài khoản Kaggle và Google Colab chính chủ song song ngay từ Tuần 1. Tuy nhiên, thực tế hạ tầng miễn phí có 3 rủi ro lớn cần tính trước:
* **Kaggle có thể chậm hơn Colab:** Tốc độ huấn luyện trên Kaggle **có thể chậm hơn** ước lượng lý thuyết (do nguy cơ nghẽn CPU/IO khi đọc ảnh từ `/kaggle/input` hoặc số vCPU hạn chế), dù bù lại có `T4×2` và chạy nền tin cậy bằng **Save & Run All (Commit)**.
* **Lỗi/ngắt phiên trên cả hai nền tảng:** Cả Kaggle và Colab đều dễ gặp disconnect, idle timeout, hết quota đột ngột, OOM hoặc sai lệch gói thư viện.
* **Cách tính quota của Kaggle:** **Quota Kaggle tính theo thời gian đồng hồ (wall-clock) của cả phiên**, không tính rời từng GPU. Do đó, khi ghép 2 job độc lập trên `T4×2` (`CUDA_VISIBLE_DEVICES=0` và `1`), **phải cân thời lượng GPU 0 và GPU 1 tương đương nhau**; nếu GPU 0 xong sau 3 giờ mà GPU 1 chạy 10 giờ, toàn bộ 10 giờ wall-clock vẫn bị trừ vào quota.

**Ước lượng ngân sách GPU thực tế** (10,082 ảnh, AMP FP16, 1 GPU T4; **chạy Smoke Test trên nền tảng chính Kaggle** để kiểm tra pipeline + `GPU util` trước khi chạy dài, và cộng **vùng đệm 25–30%** cho chạy chậm/chạy lại):

| **Nhóm thí nghiệm** | **Số run** | **Ước tính sạch / run** | **Tổng GPU đơn sạch** | **Gồm vùng đệm +25–30%** |
| :--- | :--- | :--- | :--- | :--- |
| Benchmark chính (40 ep): U-Net R34 / DeepLabv3+ R50 / SegFormer-B0 / B2 | 4 | ~4.0 / 7.0 / 3.5 / 9.0 giờ | ~23.5 giờ | ~29.5–30.5 giờ |
| Ablation B0 (30 ep, 1 nền tảng đồng nhất): 1 mốc chuẩn + 2 Loss + 1 Aug + 2 seed phụ | 6 | ~2.5 giờ | ~15.0 giờ | ~19.0–19.5 giờ |
| Ablation độ phân giải B0 (30 ep, cùng nền tảng): 256 / 384 | 2 | ~0.8 / 1.5 giờ | ~2.3 giờ | ~3.0 giờ |
| Nhánh đối chứng decoder: `U-Net (MiT-B2)` (40 ep; fallback `MiT-B1` ≈ 6h) | 1 | ~10.0 giờ | ~10.0 giờ | ~12.5–13.0 giờ |
| Run xác nhận `SegFormer-B2 + Best Recipe` (40 ep; 0h nếu nền thắng) | 1 | ~9.0 giờ | ~9.0 giờ | ~11.0–11.5 giờ |
| Mở rộng Tuần 2 (đã đăng ký): Seed 2 (`B2` / `R50` / `R34`) + Fine-tune 2 giai đoạn (`B2`) + Run đối chứng cùng mask | 5 | ~9.0 / 7.0 / 4.0 / 1.0 / 1.0 giờ | ~22.0 giờ | ~27.5–28.5 giờ |
| Chấm `VOC val` + đo FPS/VRAM (1 GPU T4 đơn cố định) + hậu xử lý/CPU | — | ~2.0–2.5h GPU + CPU | ~2.5 giờ | ~3.0 giờ |
| **Tổng cộng toàn bộ (14 run cốt lõi Tuần 1 + 5 run Tuần 2 + chấm/đo)** | **19** | — | **~84.3 giờ** | **~106–110 giờ GPU đơn** |

Tổng nhu cầu đã tính vùng đệm là **~106–110 giờ GPU đơn**, trong khi năng lực lý thuyết của 2 tài khoản Kaggle trong 2 tuần là **`2 tài khoản × 2 tuần × ~60 giờ ≈ 240 giờ GPU đơn`** (chưa tính Colab). Do đó, **quota không phải nút thắt chính; nút thắt thực sự là lịch đồng hồ (wall-clock) và độ tin cậy của phiên chạy** (rủi ro ngắt phiên, nghẽn I/O, lỗi runtime). Toàn bộ cụm Ablation B0 mặc định chạy trên **Kaggle `T4×2`** để đồng nhất tuyệt đối môi trường với Benchmark, giữ **Colab** cho hậu xử lý/Demo và làm phương án dự phòng tốc độ nếu Kaggle quá chậm dù đã tối ưu I/O.

**Quy tắc cắt giảm / ưu tiên dự phòng nếu tốc độ thực tế chậm hơn ước lượng (>25%) hoặc gặp sự cố quota:**
1. **Bảo vệ tuyệt đối nhóm cốt lõi:** Giữ nguyên tập `VOC 2012 + SBD`, giữ đủ 4 mô hình Benchmark chính (`U-Net R34`, `DeepLabv3+ R50`, `SegFormer-B0`, `SegFormer-B2`), cụm Ablation B0 chính (có thể giữ `B0 chuẩn` + `CE thuần` + `Basic Aug` + `Res 256/384`) và 1 phiên chấm `VOC val` + đo FPS/VRAM sạch.
2. **Thứ tự cắt/thu gọn khi thiếu thời gian hoặc quota:**
   * Cắt trước các run Seed 2 theo chiều ngược lại của thứ tự ưu tiên: cắt `U-Net R34 Seed 2` (-4h) → nếu vẫn thiếu, cắt `DeepLabv3+ R50 Seed 2` (-7h) và giữ `SegFormer-B2 Seed 2`;
   * Cắt nhánh `Focal+Dice` (-2.5h) và bớt 1 seed phụ của B0 (-2.5h) nếu cần rút ngắn cụm Ablation;
   * Nếu vẫn chạm trần thời gian Tuần 1, hoãn/cắt nhánh `U-Net (MiT-B2)` (-10h) hoặc giảm Benchmark từ 40 xuống 30 epoch (chỉ áp dụng đồng loạt cho cả 4 mô hình nền nếu bắt buộc, không giảm lẻ).

**Các lớp bảo vệ kỹ thuật bắt buộc:**

1. **Checkpoint local mỗi epoch & Ghi Atomic**: Lưu ghi đè `last.pt` trên đĩa cục bộ sau mỗi epoch và giữ riêng `best.pt` (chỉ lưu `model.state_dict()` ~110 MB khi `dev mIoU` tăng). File `last.pt` lưu đầy đủ: `model`, `optimizer`, `scheduler`, `scaler`, `epoch`, `best_miou`, và `RNG state` (`torch` & `cuda`); đặt seed augmentation theo `seed + epoch` để tái lập chính xác khi resume. Ghi ra file tạm `.tmp` rồi dùng `os.replace()` để tránh hỏng checkpoint cục bộ.
2. **Đồng bộ ngoài phiên an toàn & Chống tràn LFS trên Hugging Face Hub**: Không upload trực tiếp `last.pt` sau mỗi epoch. Thay vào đó, **mỗi 4–5 epoch (hoặc mỗi ~30–45 phút)** copy `last.pt` sang file snapshot riêng (`last_sync.pt`) rồi đẩy lên **Hugging Face Hub (repo private, token lưu trong Kaggle/Colab Secrets)**; đồng bộ ngay mỗi khi có `best.pt` mới. Cài đồng hồ tự dừng vòng lặp ở mốc **11 giờ** (trước ngưỡng 12 giờ của Kaggle), thực hiện copy + upload lần cuối và **bắt buộc gọi `upload_thread.join()`** trước khi thoát phiên bình thường. Cuối mỗi run đã hoàn tất, gọi **`api.super_squash_history()`** trên HF Hub để dọn sạch lịch sử LFS cũ.
3. **Điều phối theo Manifest & Pin thư viện**: Duy trì file `runs.json` (lưu `id`, `parent_run_id`, `config`, `platform`, `gpu_name` từ `torch.cuda.get_device_name(0)`, phiên bản `torch`/CUDA/`albumentations`/`transformers`/`smp`, `it/s` đo được, trạng thái `pending/running/done`) cùng mã nguồn trên Git/Kaggle Dataset; notebook chỉ đóng vai trò launcher mỏng. Toàn bộ cụm Ablation B0 phải chạy trên **cùng một nền tảng**, **cùng loại GPU cấp phát** và **pin cứng cùng bộ phiên bản thư viện**.
4. **Tận dụng Kaggle `T4×2` bằng Commit + 2 tiến trình cân tải**: Các run nặng 40 epoch bắt buộc chạy qua **Save & Run All (Commit)** thay vì phiên tương tác để tránh idle timeout; chạy đồng thời 2 run khác nhau trên `CUDA_VISIBLE_DEVICES=0` và `CUDA_VISIBLE_DEVICES=1` (`num_workers=2` mỗi tiến trình do giới hạn vCPU) với **thời lượng 2 GPU tương đương nhau** để tối ưu wall-clock quota.
5. **Kiểm thử đường găng trước khi chạy dài**: Bắt buộc chạy **Smoke test 50 iteration trên nền tảng chính Kaggle** (kiểm tra tính đúng đắn pipeline, **`GPU utilization`**, Peak VRAM, nút thắt CPU/IO — nếu `GPU util < 70%` thì chép dataset ra `/kaggle/temp`, ghi lại phiên bản `torch`/thư viện; không biến bước này thành benchmark so sánh Kaggle vs. Colab), **Unit test Albumentations & Evaluation** (`pad == 255` và 3 test chấm điểm), và **Kill-and-resume test** (train 2 epoch, ngắt ngang, resume và so khớp đường loss với chạy liền mạch).

---

## 3. Thiết kế đánh giá, đo hiệu năng và phân tích lỗi

### 3.1. Giao thức đánh giá chuẩn, kiểm thử đơn vị và thước đo

Để bảo đảm tính công bằng giữa mọi mô hình và mọi mức độ phân giải đầu vào (256 / 384 / 512), áp dụng **giao thức đánh giá ở độ phân giải ảnh gốc** thống nhất hoàn toàn với bước huấn luyện:

* Khi đánh giá ở kích thước cơ sở $S \in \{256, 384, 512\}$, **luôn resize cạnh dài của ảnh về $S$ bằng `LongestMaxSize(S)`** (dùng nhất quán cho cả $S=512$ giống lúc train), pad đều về $S \times S$, chạy suy luận, **cắt bỏ phần pad khỏi tensor logits**, sau đó **upsample bilinear logits về kích thước gốc `(H_orig, W_orig)`** rồi mới lấy `argmax` và so khớp trực tiếp với Ground Truth gốc.
* **Tuyệt đối không resize mặt nạ Ground Truth xuống 256/384** rồi chấm điểm (vì làm thay đổi đề thi giữa các mức độ phân giải). Toàn bộ quá trình so sánh ablation độ phân giải chạy trên `internal dev`.
* **Kỷ luật chấm `VOC val`:** **Mỗi checkpoint hoàn chỉnh chỉ chấm trên `VOC val` đúng 1 lần; tuyệt đối không dùng kết quả `VOC val` để điều chỉnh ngược siêu tham số hay chọn thêm cấu hình.** Để không mâu thuẫn với quy tắc này, đăng ký trước **2 đầu ra cần báo cáo cho mỗi checkpoint** (`argmax` gốc và cấu hình hậu xử lý đã chốt trên `dev`) và **thu nhận cả hai trong cùng 1 lượt suy luận duy nhất trên `VOC val`**.

**Bộ 3 bài kiểm thử đơn vị (Unit Test) bắt buộc cho pipeline chấm điểm (0 giờ GPU):**
1. Đưa dự đoán "toàn bộ là nền (`0`)" qua pipeline đánh giá phải cho mIoU đúng bằng `(tỉ lệ pixel nền trên tổng pixel hợp lệ của tập chấm) / 21` — tính giá trị kỳ vọng độc lập từ Ground Truth, không hard-code (với nền ~75% thì $\approx 3.6\%$).
2. Đưa chính mặt nạ Ground Truth làm dự đoán phải cho kết quả mIoU $= 100.0\%$ (kiểm tra xử lý đúng `ignore_index=255`).
3. Đối chiếu ma trận nhầm lẫn tự cài đặt theo từng ảnh phải khớp tuyệt đối với `torchmetrics.classification.MulticlassJaccardIndex`.

Các thước đo sử dụng cho báo cáo gồm:

* **IoU và Mean IoU (mIoU)** — *thước đo chính của Semantic Segmentation*:
  $$
  \text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}, \qquad \text{mIoU} = \frac{1}{C}\sum_{c=1}^{C}\text{IoU}_c
  $$
  **Nguyên tắc tính đúng bắt buộc**: Tuyệt đối không tính mIoU riêng trên từng ảnh rồi chia trung bình. Cách tính chuẩn là **tích lũy một ma trận nhầm lẫn toàn cục 21×21** trên toàn bộ tập đánh giá (đã loại bỏ `ignore_index=255`), sau đó mới tính $TP_c, FP_c, FN_c$ và mIoU ở cuối epoch. Trong PyTorch, sử dụng `torchmetrics.classification.MulticlassJaccardIndex(num_classes=21, average='macro', ignore_index=255)` (lưu ý thứ tự đối số là `(preds, target)`).

* **Khoảng tin cậy Bootstrap 95% (Bootstrap CI 95%)** — *đánh giá phương sai chọn mẫu trên tập đánh giá (0 giờ GPU)*:
  Lưu lại **ma trận nhầm lẫn 21×21 cho từng ảnh** (dung lượng rất nhẹ) trong quá trình suy luận trên `dev` và `val`. Sau đó chạy resample có hoàn lại 1,000 lần theo ảnh trên CPU, cộng dồn ma trận nhầm lẫn của mỗi lần resample để tính phân phối mIoU và xuất khoảng tin cậy **95% CI** cho từng mô hình và từng nhánh ablation. **Khi so sánh hai mô hình/ablation, dùng bootstrap ghép cặp**: dùng cùng một bộ chỉ số ảnh resample cho cả hai rồi lấy CI 95% của **hiệu mIoU**, và chỉ coi là khác biệt trên tập đánh giá hiện có khi khoảng này không chứa 0 (hai CI riêng lẻ chồng lấn chưa đủ để kết luận vì chúng bỏ qua tương quan theo ảnh).
  * **Giới hạn diễn giải bắt buộc của Bootstrap CI 95%:** Bootstrap chỉ đo **phương sai chọn mẫu trên tập đánh giá (`dev`/`val`)**, **không đo phương sai ngẫu nhiên của quá trình huấn luyện** (khởi tạo trọng số decoder, thứ tự mini-batch, seed augmentation). Do đó, **tuyệt đối không kết luận một chênh lệch nhỏ (ví dụ $< 1$ điểm mIoU) giữa `SegFormer-B2` và `DeepLabv3+ R50` là có ý nghĩa thống kê/học thuật nếu chưa có xác nhận đa seed**.

* **Trimap mIoU** — *thước đo chuyên biệt cho chất lượng đường biên trên PASCAL VOC*:
  Vì mặt nạ PASCAL VOC 2012 vẽ sẵn một dải biên `void=255` rộng ~5 pixel bọc quanh vật thể, sử dụng **Trimap mIoU** theo chuẩn bài báo DeepLab: dùng phép toán hình thái học giãn nở (dilation) vùng `void=255` thêm bề rộng $w \in \{5, 10, 15\}$ pixel, rồi tính mIoU chỉ trên các pixel hợp lệ (`!= 255`) nằm trong dải giãn nở đó. Thước đo này được tính hậu kỳ hoàn toàn trên CPU từ các mặt nạ dự đoán đã lưu (0 giờ GPU).

* **Dice / F1 Score** ($\text{Dice}_c = \frac{2TP_c}{2TP_c + FP_c + FN_c}$): Báo cáo như chỉ số bổ trợ đánh giá sự cân bằng Precision/Recall.

* **Pixel Accuracy (PA)** ($\text{PA} = \frac{\sum_c TP_c}{\sum_c (TP_c + FP_c)}$): Chỉ báo cáo kèm để tham khảo, **không bao giờ dùng làm tiêu chí chính**.

### 3.2. Quy trình đo hiệu năng suy luận (FPS, VRAM, GFLOPs) và hiệu chỉnh kỳ vọng tái hiện

Để đo tốc độ suy luận (FPS / latency) công bằng và chuẩn học thuật, **toàn bộ các mô hình phải được đo trong cùng một phiên notebook, trên cùng một GPU T4 đơn cố định (ví dụ `1×T4` Kaggle) và cùng phiên bản PyTorch/CUDA** — tuyệt đối không trộn số đo giữa Colab và Kaggle vào bảng độ trễ. Đặt `model.eval()`, `torch.inference_mode()`, chạy batch size = 1 với tối thiểu 50–100 vòng làm nóng (*warm-up*), sau đó đo trung bình 300–500 lần suy luận bằng **`torch.cuda.Event(enable_timing=True)`** kết hợp **`torch.cuda.synchronize()`** ở cả FP32 và FP16. Ghi kèm tổng số tham số (`sum(p.numel())`), GFLOPs tại `1×3×512×512` và Peak VRAM (`torch.cuda.max_memory_allocated()`).

**Phân biệt kết quả công bố trong bài báo gốc và kỳ vọng tái hiện trên GPU T4**: Sinh viên cần tránh nhầm lẫn với mốc **89.0% mIoU** của DeepLabv3+ (ECCV 2018, dùng Xception-65 tiền huấn luyện trên COCO + JFT-300M). Khi tái hiện trên một GPU T4 (chỉ tiền huấn luyện ImageNet-1K trên ~10,082 ảnh), có thể dùng mốc **77.2% mIoU** của `DeepLabv3+ ResNet-50` (OS=16 từ kho `VainF/DeepLabV3Plus-Pytorch`) làm **khoảng tham chiếu định hướng** — cần ghi chú rõ ràng rằng mốc 77.2% này không cùng giao thức chấm điểm (VainF huấn luyện trên đủ 10,582 ảnh `trainaug` nhưng chấm tập val bằng `center-crop 513×513`, còn đồ án chấm trên kích thước ảnh gốc). Cần nêu minh bạch rằng **hai bài báo gốc của U-Net (MICCAI 2015) và SegFormer (NeurIPS 2021) không công bố bảng chuẩn trên PASCAL VOC 2012**. Kỳ vọng về thứ hạng tương đối trên VOC 2012 val: **U-Net (ResNet-34)** dự kiến đứng dưới DeepLabv3+ ResNet-50; **SegFormer-B0** (3.8M) đánh đổi độ chính xác lấy tốc độ; còn **SegFormer-B2** (27.5M) được kỳ vọng ngang bằng hoặc vượt `DeepLabv3+ ResNet-50`.

### 3.3. Phân tích lỗi định tính và trực quan hóa kết quả

Chiều sâu khoa học của báo cáo thể hiện rõ nhất ở khả năng mổ xẻ nguyên nhân thất bại thay vì chỉ nộp một bảng điểm tổng hợp. Trong thực nghiệm, cần hệ thống hóa kết quả sai theo bốn nhóm lỗi điển hình: **ranh giới mờ / lem biên** trên cấu trúc mảnh (`bicycle`, chân `chair`, `potted plant`) gắn với hạn chế nội suy 4× từ độ phân giải H/4 của cả DeepLabv3+ lẫn SegFormer (được định lượng trực tiếp bằng **Trimap mIoU**); **bỏ sót vật thể nhỏ ở xa** (`bottle`, `bird`) do suy giảm độ phân giải ở tầng sâu, kiểm chứng trực tiếp bằng ablation độ phân giải 256 vs. 512; **nhầm lẫn liên lớp tương đồng ngữ nghĩa** (`chair` ↔ `sofa`, `cow` ↔ `sheep`/`horse`, `bus` ↔ `train`) nhằm đánh giá vai trò của trường tiếp nhận toàn cục trong SegFormer; và **mất cân bằng lớp / che khuất một phần** làm các lớp ít pixel bị lớp nền hoặc lớp phổ biến nuốt mất.

Để trình bày thuyết phục bốn nhóm lỗi này, báo cáo cần tích hợp bốn dạng hình trực quan bắt buộc: (1) **Lưới so sánh 5 cột kèm Bản đồ lỗi nhị phân (Error Map)** cho từng ảnh mẫu (Ảnh gốc | Ground Truth | U-Net | DeepLabv3+ | SegFormer-B2, đánh màu riêng FP đỏ và FN xanh dương trên Error Map để thấy ngay biên sai); (2) **Biểu đồ cột ngang Per-Class IoU của cả 21 lớp** xếp thứ tự từ thấp lên cao, so sánh song song DeepLabv3+ và SegFormer-B2; (3) **Ma trận nhầm lẫn chuẩn hóa theo hàng 21×21** (đã lọc nhãn `255`) khoanh rõ các cặp lớp hay nhầm nhất; và (4) **Bộ sưu tập Top-6 ca thất bại nặng nhất** chọn tự động theo ảnh có IoU thấp nhất trên tập `VOC val` để phân tích định tính nguyên nhân (thiếu sáng, che khuất nặng, vật quá nhỏ hoặc sai sót từ chính nhãn ground truth).
