## Thiết kế và triển khai ứng dụng Demo gọn nhẹ

Ứng dụng Demo là công cụ **kiểm chứng trực quan** cho bảng benchmark, không phải nguồn số liệu chính thức. Ưu tiên **Gradio (`gr.Blocks`)** hơn Streamlit vì Gradio không chạy lại toàn bộ script sau mỗi thao tác thanh trượt, chạy tự nhiên trên Colab/Kaggle, có link công khai tức thì và là SDK duy nhất ZeroGPU hỗ trợ. Demo chỉ nạp đúng các checkpoint `best.pt` của Bảng 1 (chọn theo `dev`): `U-Net R34`, `DeepLabv3+ R50`, `SegFormer-B0`, `SegFormer-B2`, cộng nhánh `U-Net (MiT-B2)` nếu đã huấn luyện xong. Nếu có hàng `SegFormer-B2 + Best Recipe` hoặc `SegFormer-B2 + Fine-tune 2 giai đoạn` (từ Mục 2.4 của Tài liệu D), thêm chúng như các lựa chọn riêng có nhãn rõ ràng, không thay cho `SegFormer-B2` nền (cùng quy tắc chống thiên vị bảng điểm ở Mục 2.4 của Tài liệu D).

**Phân tầng ưu tiên (khung mã nguồn dựng sớm nhờ AI agent, deploy bản cuối sau khi có `best.pt` thực tế):**
- **Bắt buộc:** hai thẻ cơ bản (chọn mô hình, overlay, chú giải kèm % diện tích, thời gian suy luận, so sánh 3 mô hình), Error Map cho ảnh mẫu, `seg_core/` dùng chung, parity test, nhãn cảnh báo trên giao diện, chạy local ổn định, video dự phòng.
- **Nên có nếu còn thời gian:** Space ZeroGPU làm link cố định, tách nền một lớp bằng mask cứng, nhãn ảnh mẫu chọn lọc, dòng tham chiếu Bảng 1.
- **Tùy chọn, làm sau cùng:** alpha mềm, xem mask trước/sau lọc, bản đồ bất đồng giữa hai mô hình, chế độ đo tốc độ có warm-up, kiểm thử chế độ CPU trên Space, Static Space, ONNX.

### 1. Giao diện: hai thẻ

**Thẻ 1 — Phân vùng đơn mô hình & Tách nền.**
- **Đầu vào:** tải ảnh bất kỳ hoặc chọn 6–8 ảnh mẫu: 3–4 ca tiêu biểu và 3–4 ca trong bộ Top-6 thất bại ở Mục 3.3 của Tài liệu D. Mỗi ảnh mẫu gắn nhãn "ca tiêu biểu" hoặc "ca thất bại (chọn tự động theo IoU thấp nhất)" và có ghi chú *mẫu được chọn lọc, không đại diện cho mIoU*. Ảnh mẫu lấy từ `VOC val`/`dev` kèm Ground Truth gốc (`SegmentationClass`).
- **Điều khiển:** chọn 1 trong các mô hình; chỉnh độ mờ lớp phủ `alpha`; bật/tắt `H-Flip TTA`; bật/tắt `Lọc thành phần liên thông` kèm ô ngưỡng diện tích (% ảnh). Giá trị mặc định = cấu hình tốt nhất đã chọn trên `dev`. Tùy chọn "hiện mask trước/sau lọc" để minh họa trực tiếp tác dụng của khâu hậu xử lý.
- **Kết quả:** ảnh overlay đặt cạnh ảnh gốc; tách nền một lớp mục tiêu (mặc định cắt bằng mask cứng, tùy chọn dùng xác suất softmax của lớp đó làm alpha mềm cho biên mượt hơn); bảng chú giải màu VOC chuẩn kèm **% diện tích từng lớp**; thẻ thông tin gồm thời gian mô hình (ms), thời gian hậu xử lý (ms), FPS, thiết bị (GPU/CPU), độ chính xác (FP32/FP16), trạng thái TTA, số tham số, và dòng **tham chiếu từ Bảng 1** (mIoU `VOC val` ± CI 95%, đọc từ file `benchmark.json` xuất ra từ script đánh giá, không gõ tay).
- **Với ảnh mẫu có nhãn:** hiển thị thêm Ground Truth (vùng `void=255` vẽ viền xám) và Error Map (FP đỏ, FN xanh dương) cùng IoU của ảnh đó, khớp với hình ở Mục 3.3 của Tài liệu D.

**Thẻ 2 — So sánh song song đa mô hình.**
- Một ảnh đầu vào được chạy **tuần tự** qua 3–4 mô hình, tick chọn trong danh sách. Mặc định `U-Net R34`, `DeepLabv3+ R50`, `SegFormer-B2` (khớp lưới 5 cột ở Mục 3.3 của Tài liệu D); tùy chọn thêm `SegFormer-B0` hoặc `U-Net (MiT-B2)` để minh họa tác động của kiến trúc bộ giải mã (cùng encoder MiT-B2 với SegFormer-B2). Mọi mô hình dùng cùng thiết lập TTA và lọc.
- Hiển thị ngang hàng các ảnh overlay kèm bảng đối chiếu: thời gian suy luận, số tham số, số lớp phát hiện được (đếm theo **cùng ngưỡng diện tích** của bộ lọc ở Thẻ 1 để không đếm đốm nhiễu), và tùy chọn bản đồ bất đồng giữa hai mô hình được chọn.
- Đặc biệt thuyết phục khi giảng viên thử ảnh ngoài tập dữ liệu ngay trong buổi chấm.

### 2. Quy tắc kỹ thuật bắt buộc

1. **Một nguồn mã duy nhất.** Gói `seg_core/` chứa transform, hàm dựng mô hình, suy luận + TTA, lọc thành phần liên thông, bảng màu VOC và hàm tính ma trận nhầm lẫn/mIoU; script huấn luyện, script đánh giá và `app.py` đều `import` từ đây, không viết lại. Khi dựng mô hình trong Demo dùng `encoder_weights=None` (hoặc config cục bộ cho SegFormer) rồi nạp `best.pt` bằng `torch.load(..., map_location="cpu", weights_only=True)`, để khởi động không phải tải lại trọng số ImageNet và vẫn chạy được khi mất mạng.

2. **Tiền xử lý y hệt lúc đánh giá:** ép RGB, `LongestMaxSize(512)` → pad → suy luận → cắt phần pad khỏi logits → upsample bilinear về kích thước gốc → `argmax` (Mục 3.1 của Tài liệu D). Hai điểm riêng của Demo:
   - `ImageOps.exif_transpose` (ảnh điện thoại hay bị xoay) **chỉ áp cho ảnh người dùng tải lên**. Ảnh mẫu có Ground Truth phải đọc đúng như script đánh giá.
   - **Giới hạn kích thước ảnh tải lên** (ví dụ cạnh dài ≤ 1280 px, thu nhỏ trước khi vào pipeline và báo rõ trên giao diện). Logits 21 kênh upsample lên ảnh điện thoại 4000×3000 tốn khoảng 1 GB RAM (21 × 12 triệu pixel × 4 byte), dễ làm sập máy hoặc Space. Ảnh mẫu VOC (≤ 500 px) không bị ảnh hưởng nên parity test giữ nguyên.

3. **Hậu xử lý khớp thiết kế ở Mục 2.1 của Tài liệu D:** TTA là trung bình softmax của ảnh gốc và ảnh lật ngang trước `argmax`; lọc thành phần liên thông áp **riêng từng lớp foreground**, ngưỡng tính theo **% diện tích ảnh**, pixel bị loại được **gán lại cho lớp có xác suất cao thứ hai**. Demo gọi đúng hàm trong `seg_core`, không tự đổi quy tắc gán lại.

4. **Test khớp điểm (parity test):** chạy pipeline của Demo trên ~20 ảnh `dev` (không dùng `VOC val`, vì mỗi checkpoint hoàn chỉnh chỉ chấm `VOC val` đúng 1 lần và không dùng `VOC val` cho kiểm thử lặp) và so với script đánh giá, **riêng từng mô hình**, cùng độ chính xác và cùng thiết lập TTA/lọc.
   - So **mặt nạ dự đoán từng pixel** và **ma trận nhầm lẫn toàn cục cộng dồn** (không lấy trung bình mIoU từng ảnh). Với 20 ảnh, nhiều lớp vắng mặt nên so ma trận nhầm lẫn hoặc IoU của các lớp có mặt, không chỉ so một con số mIoU.
   - Cùng thiết bị và FP32: kỳ vọng khớp tuyệt đối. Khác thiết bị hoặc dùng FP16: chấp nhận lệch nhỏ (đề xuất ≥ 99,9% pixel trùng và chênh mIoU < 0,1 điểm; chốt ngưỡng sau lần chạy thử đầu tiên).
   - **Chạy lại trên từng đích triển khai** (máy trình bày, Space, Colab/Kaggle), vì phiên bản thư viện và GPU khác nhau là nguồn lệch thật. Test này bắt lỗi lệch tiền xử lý hoặc lệch phiên bản giữa môi trường huấn luyện và môi trường Demo.

5. **Đo thời gian đúng cách:** đo từng mô hình riêng, tuần tự, batch size = 1, bằng `torch.cuda.Event` + `torch.cuda.synchronize()` (CPU dùng `time.perf_counter`); tách thời gian mô hình khỏi hậu xử lý; ghi rõ TTA và độ chính xác. Không chạy nhiều mô hình song song khi đo; đặt `demo.queue(default_concurrency_limit=1)` để nhiều người bấm cùng lúc không làm méo số đo.
   - **Local, Colab, Kaggle:** nạp và warm-up cả các mô hình ngay khi khởi động (vài lượt là đủ, vì đây là Demo chứ không phải benchmark 50–100 lượt).
   - **ZeroGPU:** GPU chỉ được cấp bên trong hàm gắn `@spaces.GPU`; ngoài hàm đó CUDA chỉ là giả lập. Theo docs, nạp mô hình lên `cuda` ở mức module. Vì quota người xem rất ít, **mặc định không warm-up** và hiển thị ms kèm nhãn "gồm khởi động"; chỉ khi bật ô "Chế độ đo tốc độ" mới chạy 1–2 lượt bỏ đi (bên trong hàm gắn `@spaces.GPU`) rồi mới đo. Chưa rõ GPU/tiến trình có được giữ giữa các lần gọi hay không, nên không dựa vào cờ "warm-up một lần mỗi tiến trình"; kiểm tra thực tế trên Space. Tab so sánh nên gói cả các mô hình vào **một** lần gọi `@spaces.GPU` để không xin GPU nhiều lần.

6. **Ghi nhãn trên giao diện** (ba dòng cố định):
   - *"Số đo của Demo phụ thuộc thiết bị và chỉ tính trên một ảnh nên chỉ mang tính tham khảo; số liệu chính thức là bảng benchmark đo trên một loại GPU T4, một phiên (Mục 3.2 của Tài liệu D)."*
   - *Cảnh báo phạm vi,* đặt ngay dưới ô tải ảnh: mô hình chỉ biết 20 lớp VOC + nền; vật thể ngoài danh sách (laptop, cốc, ...) sẽ bị xếp vào nền, để giảng viên không hiểu nhầm là mô hình hỏng.
   - *Nhãn ảnh mẫu chọn lọc* như mô tả ở Thẻ 1.

7. **Gói triển khai:** `seg_core/`; `app.py`; `requirements.txt` pin `torch`/`transformers`/`segmentation-models-pytorch`/`albumentations`/`gradio`; `benchmark.json`; thư mục `configs/` chứa `config.json` cục bộ của SegFormer-B0/B2 (và tham số dựng mô hình cho `smp`: tên encoder/decoder, số lớp = 21) để dựng mô hình không cần mạng; thư mục ảnh mẫu kèm Ground Truth.
   - **Trọng số:** tạo **repo model riêng cho bản phát hành**, chỉ chứa `best.pt` (`state_dict`) của từng mô hình, tách khỏi repo private dùng để đồng bộ `last.pt` khi huấn luyện (Mục 2.5 của Tài liệu D) để không kéo theo lịch sử LFS. Tổng dung lượng chỉ vài trăm MB (FP32). Repo công khai thì không cần token; repo private thì lưu `HF_TOKEN` trong Space Secrets. Luôn giữ bản copy offline trên máy.
   - **Phiên bản:** ZeroGPU chỉ hỗ trợ một danh sách PyTorch (từ 2.8.0 trở lên) và Python 3.10.13/3.12.12, nên không thể "pin y hệt lúc huấn luyện" nếu Kaggle đang dùng bản torch cũ hơn. Ghi lại phiên bản torch của Kaggle ngay ở bước smoke test; nếu lệch, pin theo danh sách của ZeroGPU và để parity test (mục 4) xác nhận kết quả vẫn khớp.

### 3. Kênh triển khai (xếp theo vai trò)

Không có kênh nào đủ cho mọi tình huống, nên tách hai vai trò: **kênh trực tiếp** (chạy ngay trong buổi bảo vệ) và **kênh cố định** (giảng viên thử lại khi chấm sau). Link `share=True` chết khi đóng phiên nên không dùng làm link nộp.

| **Kênh** | **Vai trò** | **Điều kiện & giới hạn** | **Lưu ý** |
|---|---|---|---|
| **Chạy local (PyTorch CPU/GPU)** | Kênh chính khi bảo vệ trực tiếp | Không cần mạng hay quota; chạy đủ các mô hình trên máy cá nhân với `HF_HUB_OFFLINE=1`. Nếu muốn người ngoài truy cập, thêm `share=True`: link công khai, hết hạn sau tối đa 1 tuần và chỉ sống khi máy còn bật. | Đo tốc độ từng mô hình trên chính máy sẽ trình bày để biết trước độ trễ CPU ở 512×512. Vẫn phải thử trên đúng máy vì môi trường/driver là rủi ro thật. ONNX Runtime nằm ngoài phạm vi thiết kế ở Mục 2 của Tài liệu D; chỉ cân nhắc nếu PyTorch CPU quá chậm, khi đó xuất đủ các mô hình và kiểm tra khớp logits với bản PyTorch. |
| **Hugging Face Spaces (Gradio + ZeroGPU)** | Link cố định gắn vào báo cáo và GitHub | Theo docs ZeroGPU: tài khoản free (email xác thực, **tuổi tài khoản > 30 ngày**) host được tối đa **2** Space ZeroGPU. **ZeroGPU là lựa chọn GPU miễn phí chính của nhóm**; còn tính khả dụng và giới hạn của compute CPU thông thường trên tài khoản free có thông tin khác nhau giữa các nguồn tài liệu nên cần kiểm chứng trực tiếp khi tạo Space. **Quota tính theo người truy cập (reset sau đúng 24 giờ tính từ lần dùng GPU đầu tiên):** khách ẩn danh 2 phút GPU/ngày, tài khoản free 5 phút/ngày, PRO 40 phút/ngày. Thời lượng mặc định mỗi lần gọi GPU là 60 giây. | Đặt `@spaces.GPU(duration=...)` ngắn (ví dụ 20–30 giây, chốt sau khi đo) vì docs nói duration ngắn được ưu tiên hàng đợi tốt hơn. Diễn đàn HF ghi nhận nhân viên HF từng nêu giới hạn riêng cho tài khoản free (3 lượt chạy/ngày), chưa có trong docs và chưa rõ còn hiệu lực, nên **test bằng tab ẩn danh** và nói trước với giảng viên. **Lưu ý reset quota 24 giờ:** vì khách ẩn danh chỉ có 2 phút/ngày, tuyệt đối **không test lặp lại trên máy hoặc mạng sẽ dùng để trình bày sát ngày bảo vệ**. GPU cấp không phải T4 nên ms ở đây không so được với bảng benchmark. **Lưu ý tùy chọn "chạy CPU" trên Space:** kiểm chứng thực tế khả năng chạy và giới hạn RAM/runtime ngay khi tạo Space — nếu không ổn định hoặc không khả dụng thì bỏ ngay, dùng phương án local + video + Static Space. |
| **Colab / Kaggle Notebook + `demo.launch(share=True)`** | GPU để thử nhanh hoặc dự phòng khi bảo vệ | Link share hết hạn sau 1 tuần và chỉ sống khi phiên notebook còn chạy. Trên Kaggle/Colab, mỗi thành viên sử dụng **tài khoản chính chủ của riêng mình**; Kaggle cung cấp hạn mức GPU hàng tuần (xem số giờ thực tế và ngày reset trong trang Settings), tối đa 12 giờ/phiên, cần bật Internet và xác minh số điện thoại; Colab free phân bổ GPU động, không cố định loại card hay độ dài phiên. | Giờ GPU của phiên Demo trừ chung vào quỹ quota của thành viên mở phiên, nên không bật cả ngày. Bật phiên trước ~30 phút, warm-up, mở thử link từ thiết bị và mạng khác (mạng trường có thể chặn). Phiên idle sẽ bị ngắt. |
| **Phương án cuối** | Khi mọi kênh đều hỏng, đồng thời là trang cố định không phụ thuộc GPU | Video ghi màn hình 2–3 phút + bộ ảnh kết quả tĩnh (lưới 5 cột ở Mục 3.3 của Tài liệu D). Có thể đăng lên một **Static Space** (miễn phí cho mọi tài khoản) cùng link tới Space ZeroGPU và báo cáo. | Lưu thêm bản copy trên máy và trên Drive. |

Streamlit Community Cloud bị loại khỏi kế hoạch vì đã chọn Gradio và ZeroGPU chỉ hỗ trợ Gradio; không cần theo dõi thêm.

### 4. Lịch kiểm tra (đồng bộ tiến độ 2 tuần)

Nhờ **AI agent**, mã nguồn khung Demo `v3` (`app.py`, giao diện 2 thẻ, tích hợp `seg_core/`) có thể **dựng xong sớm ngay trong Tuần 1 song song với quá trình huấn luyện**. Tuy nhiên, việc **deploy bản cuối** và **chạy parity test chính thức** vẫn gắn chặt với mốc có các checkpoint `best.pt` thực tế:

- **Ngay hôm nay (Sáng Thứ 2, 07/12):** kiểm tra email xác thực HF và **tuổi tài khoản (cần > 30 ngày)** của cả 2 thành viên; nếu cả hai đều chưa có tài khoản đủ 30 ngày thì chốt sớm phương án chạy local + Colab/Kaggle `share=True` + Static Space ngay từ đầu (không đợi tới T3).
- **Chiều T2 – T3 Tuần 1 (song song trong lúc GPU đang train):** dựng khung Demo `v3` bằng AI agent; tạo thử Space ZeroGPU (nếu đủ điều kiện > 30 ngày) bằng trọng số khởi tạo giả / dummy `SegFormer-B0`, mở link ở chế độ ẩn danh, kiểm chứng thực tế khả năng chạy và độ ổn định của nhánh CPU trên Space, ghi lại phiên bản `torch` Kaggle và đối chiếu với danh sách ZeroGPU hỗ trợ.
- **Giữa – Cuối Tuần 1 (khi các mô hình đầu tiên có checkpoint trên `dev`):** nạp vào `seg_core/`, chạy parity test sớm để bắt lỗi tiền xử lý/thư viện trước khi kết thúc Tuần 1.
- **Giữa Tuần 2 (sau phiên chấm `VOC val` và chốt Bảng 1):** thay toàn bộ bằng `best.pt` cuối (gồm các mô hình nền, `U-Net (MiT-B2)` và các hàng mở rộng nếu có), cập nhật `benchmark.json`, chốt bộ ảnh mẫu từ Top-6 ở Mục 3.3 của Tài liệu D, đẩy trọng số lên repo model bản phát hành và deploy bản Demo `v3` cuối lên Space ZeroGPU.
- **Cuối Tuần 2 (trước buổi bảo vệ / nộp bài 1 ngày):** chạy lại **parity test chính thức trên từng đích triển khai** (máy trình bày, Space ZeroGPU, Colab/Kaggle dự phòng), copy trọng số offline (`HF_HUB_OFFLINE=1`), chạy thử trên đúng máy trình bày, quay video dự phòng 2–3 phút, cập nhật Static Space.
- **Trước giờ bảo vệ trực tiếp ~30 phút:** bật phiên Colab/Kaggle dự phòng (nếu dùng), warm-up, mở link từ thiết bị và mạng khác để kiểm tra thông suốt.

Các quy định hạ tầng miễn phí thay đổi thường xuyên, nên kiểm tra lại docs trước buổi bảo vệ.

### Nguồn đối chiếu

- Gradio, chia sẻ link (link share hết hạn sau 1 tuần): https://www.gradio.app/guides/sharing-your-app
- HF ZeroGPU (quota, giới hạn host, phiên bản torch/Python, `duration`, cách nạp mô hình): https://huggingface.co/docs/hub/spaces-zerogpu
- HF Spaces tổng quan (tổng quan phân loại Space, Static Space miễn phí và chính sách tài nguyên): https://huggingface.co/docs/hub/en/spaces-overview
- Giới hạn lượt chạy ZeroGPU (diễn đàn, thông tin gián tiếp, chưa có trong docs): https://discuss.huggingface.co/t/what-is-the-free-zerogpu-quota-for-1-space/178610
- Kaggle Notebooks (chính sách quota GPU hàng tuần, thời lượng phiên tối đa 12 giờ, chạy nền Save & Run All): https://www.kaggle.com/docs/notebooks
- Google Colaboratory FAQ (chính sách phân bổ tài nguyên động, thời gian chạy và giới hạn GPU miễn phí): https://research.google.com/colaboratory/faq.html


---
### Hướng dẫn sử dụng ứng dụng

Chỉnh sửa nội dung demo
1. Sau khi chỉnh sửa: Kiểm tra code và unit tests
	```powershell
	ruff check .
	pytest -q tests/
	```
2. Nếu có chỉnh sửa Logic cần chạy thêm `parity_test.py`
	chạy lại `scripts/parity_test.py` trên 20 ảnh `artifacts/parity_dev_20` (CPU FP32) để xác nhận vẫn đạt `100.0%` từng pixel.
3. Đồng bộ lại `release_bundle/`
	Chạy lại `export_release_bundle.py` để chép bản `app.py` (và `seg_core/` nếu có sửa) mới nhất vào `release_bundle/`
	```powershell
	python scripts/export_release_bundle.py `
	  --artifacts-dir artifacts `
	  --out-dir release_bundle `
	  --static-dir static_space `
	  --samples-dir assets/samples `
	  --plots-dir artifacts/plots `
	  --runs-path runs.json `
	  --configs-dir configs
	```
4. Kiểm tra lại demo
	Mở bản chạy từ `release_bundle` để soi kỹ giao diện mới và toàn bộ thao tác ở cả 2 thẻ trước khi đẩy: 
	```powershell
	$env:SEG_BUNDLE_DIR = "release_bundle"
	$env:HF_HUB_OFFLINE = "1"
	$env:TRANSFORMERS_OFFLINE = "1"
	python app.py
	```
	- `http://127.0.0.1:7860`: kiểm tra Overlay + GT + Error Map + tách nền RGBA), 1 ảnh tải lên ngoài đời (> 1280 px) và Thẻ 2 so sánh nhiều mô hình
5. Commit lên GitHub và Đẩy lên HF Space
	- Cần xác nhận đã tắt demo gỡ cờ offline để tránh chặn bước upload lên Hugging Face
		Cách tắt: `Ctrl` + `C` tiến trình web demo và chạy gỡ cờ offline
		```powershell
		Remove-Item Env:HF_HUB_OFFLINE, Env:TRANSFORMERS_OFFLINE, Env:SEG_BUNDLE_DIR -ErrorAction SilentlyContinue
		```
	- Push lên github
	- Push lên HF: `pikasonix/voc-seg-release`
		chạy lại script upload từ `release_bundle/` lên **HF Space ZeroGPU** (`pikasonix/voc-seg-demo`
		```powershell
		# 1. Thay đúng Space ID bạn đã tạo và Token có quyền Write
		$env:HF_SPACE_ID = "pikasonix/voc-seg-demo"
		$env:HF_SPACE_TOKEN = "hf_xxxxxxxx"
		
		# 2. Đóng gói mã nguồn sạch từ release_bundle/ và đẩy lên HF Space
		@'
		import os, shutil
		from pathlib import Path
		from huggingface_hub import HfApi
		
		space_id = os.environ["HF_SPACE_ID"].strip()
		token = os.environ["HF_SPACE_TOKEN"].strip()
		assert token and token != "hf_xxxxxxxx", "Hãy thay hf_xxxxxxxx bằng HF Token có quyền Write vào Space."
		
		bundle = Path("release_bundle")
		assert (bundle / "app.py").is_file(), "Chưa thấy release_bundle/app.py — hãy chạy export_release_bundle.py trước."
		
		staging = Path("artifacts/_tmp_space_upload")
		if staging.exists():
		    shutil.rmtree(staging)
		staging.mkdir(parents=True)
		
		# Chỉ lấy mã nguồn, cấu hình, mẫu ảnh và metadata (KHÔNG copy checkpoints/)
		for rel in ["app.py", "benchmark.json", "locked_postprocess.json", "release_manifest.json"]:
		    shutil.copy2(bundle / rel, staging / rel)
		
		for folder in ["seg_core", "configs", "samples"]:
		    shutil.copytree(
		        bundle / folder,
		        staging / folder,
		        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".gitkeep"),
		    )
		
		# Đổi requirements-zerogpu.txt -> requirements.txt cho container ZeroGPU
		shutil.copy2(bundle / "requirements-zerogpu.txt", staging / "requirements.txt")
		
		print("Files staged for Space:")
		for p in sorted(staging.rglob("*")):
		    if p.is_file():
		        print(f"  {p.relative_to(staging).as_posix()} ({p.stat().st_size / 1024:.1f} KB)")
		
		api = HfApi(token=token)
		api.upload_folder(
		    folder_path=str(staging),
		    repo_id=space_id,
		    repo_type="space",
		    commit_message="Update Gradio demo app on ZeroGPU Space",
		)
		shutil.rmtree(staging)
		print(f"\nUPLOAD DONE -> https://huggingface.co/spaces/{space_id}")
		'@ | python -
		```