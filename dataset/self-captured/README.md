# Ảnh tự chụp

Ảnh được xếp theo `<tập>/<lớp>/<tên-ảnh>.jpg`. Tên lớp gồm `ballpen`, `pencil`, `eraser`, `backpack`. Đợt hiện tại có 8 ảnh ba lô dùng cho `train` và 24 ảnh test thuộc ba lớp còn lại. Mỗi ảnh có một lớp mục tiêu. Một số ảnh có hai bút chì cùng mẫu trong khung. [Danh sách ảnh và bối cảnh](metadata.csv)

```text
train/backpack/backpack_sang1.jpg
test/ballpen/ballpen_sang1.jpg
test/eraser/eraser_hoatiet1.jpg
test/pencil/pencil_den1.jpg
```

Validation dùng ảnh công khai. Khi bổ sung ảnh để đánh giá model đã điều chỉnh, giữ cả nhóm chụp trong cùng một tập và dùng mẫu vật mới nếu có thể. Các bản JPEG trong thư mục đã bỏ metadata EXIF và XMP. Ảnh nguồn được giữ trong `runs/self-captured-originals/` trên máy làm bài.
