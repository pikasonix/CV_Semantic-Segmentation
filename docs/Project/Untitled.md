### 1. GradScaler 
(tính toán trên FP16 thay vì FP32 để tiết kiệm thời gian tính toán và VRAM)
Ví dụ mạng mini 2 tầng:  $\text{Ảnh } x \xrightarrow{\times w_1} h \xrightarrow{\times w_2} \hat{y} \xrightarrow{\text{so với nhãn}} \text{Loss } (L)$
- **Forward:** Dữ liệu tính $h \to \hat{y} \to L$. PyTorch ghi lại toàn bộ các phép toán vào đồ thị tính toán
- **Backward:** Đi từ phải sang trái:
    1. **Loss**: Tính  $\hat{y}$ ảnh hưởng $L$ bao nhiêu: $\frac{\partial L}{\partial \hat{y}}$
    2. **Decoder ($w_2$)**: đạo hàm của $w_2$ = gradient từ Loss truyền về $\times$ đạo hàm cục bộ:  $\frac{\partial L}{\partial w_2} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial w_2}$ $\to$ cộng dồn vào `w2.grad`
    3. **Encoder ($w_1$)**: (Tương tự) đạo hàm của $w_1$ = nhân dồn các đạo hàm: $\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial h} \cdot \frac{\partial h}{\partial w_1}$             $\to$ cộng dồn vào `w1.grad`
	* Vấn đề: với mạng lớn (SegFormer) khi đi ngược về các lớp sâu ở Encoder $\to$ phải nhân nhiều số nhỏ liên tiếp $\to$ gradient rất nhỏ (`1e-6`, `1e-9`...) (mà **FP32** $\approx 10^{-45}$, **FP16** $\approx 6 \times 10^{-8}$)
		* Khi gradient = 0.0, các layer trước sẽ ngừng học
- Cách `GradScaler` giải quyết: 
	- Nếu `Loss` $\times$ hằng số $k$ $\to$ mọi gradient trong mạng $\times$ $k$ lần:  $\frac{\partial (k \cdot L)}{\partial w} = k \cdot \frac{\partial L}{\partial w}$
	- (Khôi phục) Đến Optimizer chia ngược `.grad` cho $k$ (FP32) (trước khi `AdamW` cập nhật trọng số)

### 2. AdamW



### 3. PolyLR








