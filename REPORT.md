# Đồ dùng học tập · Từ vựng Anh–Trung

## 1. Ý tưởng

App giúp học sinh luyện từ vựng qua ảnh một món đồ dùng học tập. Sau khi chọn ảnh, người học đoán tên rồi mở đáp án tiếng Anh, tiếng Trung và pinyin. Mục tiêu là trả đúng cặp từ cho ít nhất 80% ảnh test tự chụp, tính cả ảnh app báo chưa chắc trong mẫu số.

## 2. Dữ liệu (data card)

Office Items cung cấp ảnh bút bi, bút chì và tẩy. SSD_Backpacks cung cấp ảnh ba lô. Cả hai bản xuất Roboflow ghi giấy phép CC BY 4.0. Mã chuẩn bị đọc nhãn YOLO và cắt ảnh theo khung, hoặc theo hình chữ nhật bao quanh đa giác nếu nhãn là đa giác. [Office Items v1](https://universe.roboflow.com/dhruvs-dataset-kszei/office-items-plugt-bj6yn/dataset/1) · [SSD_Backpacks v1](https://universe.roboflow.com/perception-project/ssd_backpacks/dataset/1)

| Lớp | Train | Val | Test công khai |
|---|---:|---:|---:|
| Bút bi | 337 | 91 | 44 |
| Bút chì | 469 | 142 | 114 |
| Tẩy | 182 | 24 | 17 |
| Ba lô | 260 | 46 | 65 |

Office Items giữ tập gốc sau khi bỏ các ảnh thuộc năm nhóm trùng SHA-256 giữa nhiều tập. SSD_Backpacks chỉ có `valid/`, nên chia lại theo SHA-256 của ảnh gốc, xấp xỉ 70/15/15 theo số ảnh gốc. Các khung cắt từ cùng một ảnh nguồn nằm chung một tập. Mỗi bộ có `manifest.csv` lưu đường dẫn ảnh gốc, mã băm và tọa độ cắt.

Rà trực quan cả 240 ảnh test công khai. Có 199 ảnh phù hợp sơ bộ và 41 ảnh cần kiểm thêm vì quá mờ, bị che hoặc có nhiều vật trong khung. Một số ảnh ba lô còn phần mặt người nên ảnh công khai đã cắt được tạo lại cục bộ từ nguồn tải. Để tìm ảnh gần trùng, so 104 ảnh nguồn test với 870 ảnh nguồn train/val bằng dHash Hamming ≤ 4 và sai khác RGB trung bình ≤ 10/255 khi thu nhỏ về 24 × 24. Rà trực quan 10 cặp ứng viên, xác nhận một cặp test–validation gần trùng. Ngưỡng lọc có thể bỏ sót các biến thể bị cắt hoặc xoay mạnh. [Rà nhãn từng ảnh](docs/public-test/label-review.csv) · [Rà cặp ảnh nguồn](docs/public-test/near-duplicate-review.csv)

Người làm bài bổ sung 32 ảnh tự chụp. Tám ảnh cùng một ba lô được dùng để train, gồm bốn cặp chụp dưới đèn sáng, trên nền họa tiết tối, khi tắt đèn và trên nền nhiều đồ. Hai mươi bốn ảnh còn lại được giữ cho test, gồm 8 ảnh bút bi, 8 ảnh tẩy và 8 ảnh bút chì. Mỗi lớp có hai ảnh trong mỗi bối cảnh gồm đèn sáng với giấy đặt cạnh vật, nền họa tiết tối, nền đen và tắt đèn. Đã rà cả 32 ảnh theo lớp, kiểm tra trùng byte với dữ liệu train/val khi đo, và bỏ EXIF/XMP khỏi các bản JPEG trong repo. Một số ảnh bút chì chứa hai cây cùng mẫu và vẫn mang một nhãn `pencil`. [Danh sách ảnh và bối cảnh](dataset/self-captured/metadata.csv)

## 3. Model và train

Model dùng hồi quy logistic, tăng trọng số cho những lớp có ít ảnh hơn. Ảnh được thu về 64 × 64 để giữ chi phí thấp trên CPU. Đặc trưng gồm hướng cạnh, màu theo vùng và tỷ lệ khung ảnh gốc. Lần train cuối mất khoảng 24 giây với 1.256 ảnh đầu vào gồm 1.248 ảnh công khai và 8 ảnh ba lô tự chụp. Mỗi ảnh train có thêm một bản lật ngang và một bản xoay 90 độ để model thấy vật theo nhiều hướng, tổng cộng 3.768 mẫu. Script chọn cấu hình và ngưỡng trên 303 ảnh validation công khai bằng chi phí 1 cho câu sai và 0,35 cho câu bỏ qua. Cấu hình chốt là `C = 0.003`, ngưỡng `0.55`. [Log train](models/stationery-final/train-log.json) · [Trọng số](models/stationery-final/model.npz)

## 4. Đo trung thực

Kết quả test: Accuracy = 0.083333

Tập test tự chụp gồm 24 ảnh từ ba lớp, cho kết quả **2/24 đúng (8,3%)**, 11 ảnh trả từ sai và 11 ảnh báo chưa chắc. Tính ảnh báo chưa chắc vào mẫu số. Hai ảnh đúng đều thuộc lớp bút chì. Trong 11 ảnh trả sai, có 10 ảnh bị nhận nhầm thành ba lô. Bản hiện tại chưa đạt mục tiêu 80% và đợt tự chụp này chưa đo lớp ba lô. [Log test tự chụp](docs/test-metrics.txt) · [Dự đoán từng ảnh](docs/test-predictions.csv) · [Danh sách lỗi](docs/test-errors.csv)

Cùng trọng số và ngưỡng `0.55`, lần đo ban đầu trên 240 ảnh test công khai đủ bốn lớp ghi nhận **140/240 đúng (58,3%)**. Sau khi rà, thống kê lại các dự đoán đã lưu và bỏ hai ảnh cắt thuộc ảnh nguồn gần trùng validation. Số đối chiếu là **138/238 đúng (58,0%)**, sai 49 ảnh và báo chưa chắc 51 ảnh. Thống kê vẫn dùng nhãn công khai cho 41 ảnh chưa xác nhận chắc, nên chỉ xem đây là phép đo bổ sung. Kết quả chính trên 24 ảnh tự chụp giữ nguyên. [Log công khai ban đầu](docs/public-test/test-metrics.txt) · [Đối chiếu sau rà](docs/public-test/audited-metrics.txt)

**Ba lỗi minh họa**

1. **`ballpen_hoatiet2.jpg`** · Bút bi bị nhận thành ba lô với điểm 0,937. Thân bút trong và mảnh, trong khi vải xanh đậm có nhiều đường chỉ chiếm phần lớn ảnh. Hai ảnh bút bi trên nền này đều bị nhận thành ba lô. Điều đó gợi ý model có thể đang dựa quá nhiều vào nền.

   ![Bút bi trong trên nền họa tiết bị nhận nhầm thành ba lô](docs/errors/ballpen_hoatiet2.jpg)

2. **`eraser_sang2.jpg`** · Ảnh tẩy dưới đèn bị từ chối. Dự đoán cao nhất là ba lô với điểm 0,316. Viên tẩy xám chỉ chiếm phần giữa khung, bên cạnh còn có giấy và nền gỗ. Ca này cho thấy ảnh đủ sáng vẫn có thể bị từ chối khi vật chiếm ít diện tích trong khung.

   ![Viên tẩy xám trên bàn gỗ bị từ chối](docs/errors/eraser_sang2.jpg)

3. **`pencil_sang1.jpg`** · Model xếp bút chì cao nhất nhưng chỉ đạt 0,441, dưới ngưỡng 0,55, nên app không hiện đáp án. Trong ảnh có hai cây bút nằm cạnh giấy. Đây là lỗi do từ chối, dù nhãn đứng đầu đúng.

   ![Hai bút chì cạnh tờ giấy dưới đèn bị từ chối](docs/errors/pencil_sang1.jpg)

Ảnh test tự chụp lặp một số vật qua nhiều bối cảnh. Hai ảnh đúng cùng nằm ở nhóm tắt đèn, nhưng số vật và số lần chụp quá ít để kết luận ánh sáng yếu giúp nhận diện. Kết quả chưa đại diện cho các mẫu bút và tẩy khác, và chưa có số đo trên một ba lô tự chụp chưa từng train.

## 5. App

App desktop chạy tại máy. Người dùng chọn ảnh, đoán từ rồi bấm **Hiện đáp án** để xem tiếng Việt, English, 中文 và pinyin. Ảnh dưới ngưỡng sẽ hiện lời nhắc chụp lại. Ba ảnh demo được chụp từ cửa sổ app chạy với trọng số cuối và ảnh tự chụp.

- Bút chì được nhận đúng, app hiện **Pencil · 铅笔 · qiānbǐ**. [Ca nhận đúng](docs/demo/01-nhan-dung.png)
- Tẩy được chụp dưới đèn nhưng app chưa chắc và yêu cầu ảnh khác. [Ca cần chụp lại](docs/demo/02-can-chup-lai.png)
- Bút bi trên nền họa tiết bị nhận thành ba lô, dẫn tới cặp từ sai. [Ca nhận nhầm](docs/demo/03-nhan-nham.png)

## 6. Thử nghiệm thêm (tuỳ chọn)

Giữ nguyên ảnh train, đặc trưng và 303 ảnh validation công khai, rồi thử hai mức `C` của hồi quy logistic. Với `C = 0.1`, model đoán đúng lớp 61,1% trước ngưỡng. Với `C = 0.003`, tỷ lệ này là 67,3%. Cấu hình sau ở ngưỡng 0,55 được chọn theo chi phí trên validation. Với cấu hình đó, app trả đúng cặp từ ở 158/303 ảnh (52,1%). Hai tập test chỉ được đo sau khi chốt cấu hình. [So sánh cấu hình và ngưỡng](models/stationery-final/train-log.json)

**Bonus · Ảnh train có thêm nền thật.** Giả thuyết là model học từ ảnh cắt rộng sẽ ít trả sai hơn khi vật chiếm ít diện tích. Hai phiên bản dùng cùng ảnh train, 3.768 mẫu mỗi phiên bản, cùng hồi quy logistic và cùng ngưỡng 0,55. Phiên bản thử thay bản xoay cắt sát của 1.248 ảnh công khai bằng bản xoay cắt rộng hơn từ ảnh nguồn. Cả hai được đo trên cùng 303 vị trí vật ở validation, mỗi vị trí có một bản cắt sát và một bản cắt rộng, tối đa gấp đôi chiều rộng và chiều cao trong giới hạn ảnh gốc.

| Validation | Phiên bản | Đoán đúng trước ngưỡng | Trả đúng | Trả sai | Chưa chắc |
|---|---|---:|---:|---:|---:|
| Cắt sát | Gốc | 204/303 | 158 | 48 | 97 |
| Cắt sát | Thêm nền | 185/303 | 144 | 64 | 95 |
| Cắt rộng | Gốc | 140/303 | 106 | 106 | 91 |
| Cắt rộng | Thêm nền | 152/303 | 105 | 87 | 111 |

Ở ảnh cắt rộng, thêm nền tăng số đoán đúng trước ngưỡng từ 140 lên 152 và giảm 19 câu trả sai. Với ngưỡng hoạt động, model từ chối thêm 20 ảnh và số trả đúng giảm một. Trên ảnh cắt sát, số trả đúng giảm 14. Kết quả cho thấy đánh đổi giữa trả sai và từ chối, nên phiên bản thử vẫn ở phạm vi validation. Không dùng hai tập test trong thí nghiệm bonus. [Mã thí nghiệm](src/compare_context.py) · [Kết quả đầy đủ](docs/bonus-validation.json)

## 7. Hạn chế và bước tiếp

Khoảng cách giữa hai tập test cho thấy model hiện tại còn yếu với ảnh có nhiều nền và vật chiếm ít khung. Bước tiếp theo là thu ảnh train và validation nguyên cảnh cho cả bốn lớp, với nhiều vật và bối cảnh cho mỗi lớp, rồi so sánh mô hình hiện tại với một bộ trích đặc trưng học sâu trên validation. Cần một nhóm ảnh test mới, gồm cả một ba lô chưa dùng để train, để kiểm tra bản cải tiến.

## 8. Cách chạy lại

Chạy từ gốc repo. Môi trường đã kiểm tra dùng Python 3.13 trên Windows, kèm Tkinter để mở cửa sổ. App có thể chạy với trọng số đi kèm. Nếu cần train hoặc đo lại, tải hai bản ZIP YOLOv8 ở mục 2 và giải nén. Repo bỏ qua `dataset/public/` để tránh đăng lại ảnh có thể nhận diện người. Chạy lệnh PowerShell dưới đây với đường dẫn thực tế và thư mục đích chưa tồn tại.

```powershell
& .\src\prepare_office_items.ps1 -Source '<thu-muc-Office-Items>' -Output 'dataset/public/office-items'
& .\src\prepare_office_items.ps1 -Source '<thu-muc-SSD-Backpacks>' -Output 'dataset/public/ssd-backpacks' -Classes backpack -FilePrefix backpack -RepartitionValidation
```

Để mở app với trọng số đã lưu, cài thư viện rồi chạy các lệnh dưới đây.

```powershell
python -m venv .venv
$LabPython = '.\.venv\Scripts\python.exe'
& $LabPython -m pip install -r requirements.txt
& $LabPython src/app.py --model models/stationery-final/model.npz
```

Các lệnh sau tái tạo trọng số, log train và kết quả trên hai tập test đã báo cáo. Cờ `--allow-missing-classes` cho biết tập tự chụp thiếu ba lô. Script train chỉ đọc `train` và `val`.

```powershell
& $LabPython src/train_stationery.py --output models/stationery-final
& $LabPython src/evaluate_stationery.py --model models/stationery-final/model.npz --data dataset/self-captured --split test --allow-missing-classes --output docs
& $LabPython src/evaluate_stationery.py --model models/stationery-final/model.npz --data dataset/public/office-items dataset/public/ssd-backpacks --split test --output docs/public-test
& $LabPython verify.py
```

Để chạy lại phần bonus, dùng hai thư mục dữ liệu nguồn đã giải nén ở trên. Script tạo `docs/bonus-validation.json` từ các tập train và validation.

```powershell
& $LabPython src/compare_context.py --office-source '<thu-muc-Office-Items>' --backpack-source '<thu-muc-SSD-Backpacks>'
```
