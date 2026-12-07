# Nhật ký sửa đổi & lỗi cài đặt khi chạy repo chính thức `uoguelph-mlrg/Cutout`

Tài liệu này ghi lại chi tiết toàn bộ các lỗi tương thích từ mã nguồn gốc năm 2017 (`uoguelph-mlrg/Cutout`, viết cho PyTorch 0.2–0.4 / Python 2–3 đời đầu) trên PyTorch 2.x và những phần cần sửa để chạy đúng quy tắc P9 (tập con CIFAR-10 của P2 + Early Stopping).

## 1. Lỗi tương thích PyTorch 2.x và cách khắc phục

| # | Đoạn code gốc trong `uoguelph-mlrg/Cutout` | Lỗi / hành vi sai trên PyTorch 2.x | Cách sửa trong `author_repo/` |
| --- | --- | --- | --- |
| 1 | `xentropy_loss.data[0]` trong `train.py` | Gây `IndexError: invalid index of a 0-dim tensor` do PyTorch >= 0.4 trả về tensor 0-chiều cho loss vô hướng | Đổi thành `float(xentropy_loss.item())` |
| 2 | `from torch.autograd import Variable` và `Variable(images, volatile=True)` trong `test()` | `Variable` đã bị loại bỏ ngữ nghĩa cũ; `volatile=True` bị bỏ qua nên PyTorch vẫn dựng đồ thị tính toán khi eval, gây tốn VRAM và lỗi cảnh báo | Xóa `Variable`, bọc hàm đánh giá bằng `@torch.no_grad()` và `model.eval()` |
| 3 | `scheduler.step(epoch)` đặt ở **đầu** vòng lặp epoch | Từ PyTorch >= 1.1 gọi `scheduler.step()` trước `optimizer.step()` bị cảnh báo bỏ qua mốc LR đầu tiên; tham số `epoch` cũng bị deprecated | Chuyển `scheduler.step()` (không truyền `epoch`) xuống **cuối** epoch sau khi `optimizer.step()` chạy xong |
| 4 | `correct += (pred == labels.data).sum()` | Trả về `0-dim GPU Tensor` thay vì số Python nên khi ghi vào `CSVLogger` bị thành chuỗi `"tensor(..., device='cuda:0')"` | Dùng `int((pred_cls == labels).sum().item())` |
| 5 | Gọi `.cuda()` cứng trên model, criterion và tensor | Sẽ văng `RuntimeError` / `AssertionError` nếu máy không có CUDA hoặc truyền `--no-cuda` | Dùng `device = torch.device("cuda" if use_cuda else "cpu")` và `.to(device)` |
| 6 | Mở file CSV `open(filename, 'w')` không có `newline=''` | Trên Windows sinh dòng trống xen kẽ giữa các hàng trong CSV | Dùng `open(filename, 'w', newline='', encoding='utf-8')` và ép `.item()` trong `CSVLogger` |

## 2. Sửa đổi theo yêu cầu thí nghiệm P9

1. **Dùng đúng tập con CIFAR-10 của P2 (`10.000` ảnh train + `10.000` ảnh test gốc):**
   - Repo gốc nạp toàn bộ `50.000` ảnh train CIFAR-10.
   - Đã thêm hàm `create_stratified_subset_indices()` khớp 100% logic của `src/dataset.py` (`samples_per_class=1000`, `val_ratio=0.1`, `subset_seed=42`) để tách đúng **9.000 ảnh train** (900/lớp) và **1.000 ảnh validation** (100/lớp).
2. **Chống rò rỉ dữ liệu & giữ nguyên tập test cho đánh giá cuối cùng:**
   - Repo gốc gọi `test_acc = test(test_loader)` ở cuối **mỗi epoch** (không có tập validation).
   - Sửa lại bằng cách khởi tạo 2 đối tượng `CIFAR10(train=True)`: bản train gắn `train_transform` (Crop + Flip + Cutout), bản val gắn `test_transform` (chỉ `ToTensor` + `Normalize`). Trong lúc train chỉ đánh giá trên `val_loader`; chỉ đánh giá `test_loader` **đúng 1 lần** ở cuối bằng checkpoint validation tốt nhất.
3. **Thêm Early Stopping (`patience=15`) theo Validation Accuracy:**
   - Lưu trọng số tốt nhất trong RAM (`best_state`), đếm số epoch liên tiếp không cải thiện `val_acc`, dừng sớm khi đạt `patience=15`, khôi phục `best_state` rồi mới tính `test_acc` và `test_err = 100 - test_acc`.
4. **Cố định seed cho DataLoader worker (`_seed_worker`):**
   - Do `Cutout.__call__` dùng `np.random.randint()`, khi `num_workers > 0` phải đồng bộ seed NumPy trong từng worker qua `worker_init_fn` và `generator=torch.Generator().manual_seed(seed)`.
