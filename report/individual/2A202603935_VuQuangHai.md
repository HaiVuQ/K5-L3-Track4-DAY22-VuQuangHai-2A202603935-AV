# Báo cáo Day 22 · Nhánh AV · Vũ Quang Hải · 2A202603935

Môi trường: Python 3.10.0, numpy 2.2.6 (scipy 1.15.3), máy Intel(R) Core(TM) i3-3217U CPU @ 1.80GHz (Windows). Lệnh đã chạy: `python run_all.py all`, `python run_all.py select`, `python run_all.py reliability`, `python verify.py --rerun`.

## 1. Giai đoạn gây nhiều lỗi nhất

Bảng FN theo giai đoạn và FP theo loại, seed 0–4 (từ `results.json["failures"]`):

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
|---|---|---|---|---|---|---|
| easy | 0 | 2 | 0 | 40 | 105 | 2709 |
| hard | 0 | 4 | 20 | 124 | 213 | 4340 |

**Nhận xét (vì sao precision thấp dù recall cao):**
- **Về FN:** Giai đoạn gây nhiều bỏ sót nhất ở cả hai mức là `box_or_merge` (40/42 FN ở `easy`, chiếm 95.24%; 124/148 FN ở `hard`, chiếm 83.78%). Nguyên nhân là các xe ở gần nhau hoặc gần vật cản bị gom chung thành một cụm (merge) hoặc cụm bị che khuất một phần khiến tâm hộp L-shape lệch quá ngưỡng ghép 2.0 m. Ở `hard`, `size_filter` cũng tăng lên 20 FN do mật độ che khuất và nhiễu cao hơn (0.06 m) làm hộp khớp ra vượt hoặc thiếu ngưỡng kích thước hợp lệ. `ground` bằng 0 FN ở cả hai mức vì mặt đường tổng hợp phẳng và RANSAC 300 vòng tách mặt đường chính xác.
- **Về FP và vì sao precision thấp dù recall cao:** Trên pipeline mặc định (`grid` 0.3 m, `ground_dist` 0.15 m), recall đạt 0.8333 (`easy`) và 0.7098 (`hard`), nhưng precision chỉ đạt 0.0694 (`easy`) và 0.0737 (`hard`). Lý do là `FP clutter` chiếm áp đảo: 2709/2814 FP (96.27%) ở `easy` và 4340/4553 FP (95.32%) ở `hard`. Pipeline LiDAR cổ điển chỉ dựa trên hình học (tách mặt đường, gom cụm và lọc kích thước hộp), không có bộ phân loại ngữ nghĩa nên mọi vật thể tĩnh không có nhãn như cột đèn, cây cối, bờ tường (120 cột ở `easy`, 200 cột ở `hard`) có kích thước lọt qua bộ lọc đều trở thành phát hiện giả.

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Một số dòng tiêu biểu từ `results.json["sweep"]["mean_over_seeds"]` (trung bình trên seed 0–4):

| Mức | Thuật toán | cluster_dist (m) | ground_dist (m) | P | R | mean IoU | ms/frame |
|---|---|---|---|---|---|---|---|
| easy | grid | 0.2 | 0.15 | 0.0462 | 0.8748 | 0.4114 | 138.66 |
| easy | grid | 0.3 | 0.08 | 0.0692 | 0.8303 | 0.6284 | 117.51 |
| easy | grid | 0.3 | 0.15 | 0.0691 | 0.8303 | 0.6281 | 110.33 |
| easy | grid | 0.3 | 0.30 | 0.0692 | 0.8303 | 0.6270 | 121.41 |
| easy | grid | 0.5 | 0.15 | 0.0851 | 0.7604 | 0.8253 | 97.82 |
| easy | dbscan | 0.3 | 0.15 | 0.0450 | 0.8517 | 0.4150 | 332.49 |
| easy | dbscan | 0.5 | 0.15 | 0.0752 | 0.8229 | 0.6708 | 405.63 |
| easy | dbscan | 0.8 | 0.15 | 0.0874 | 0.7909 | 0.8232 | 540.88 |
| hard | grid | 0.2 | 0.15 | 0.0606 | 0.7982 | 0.3301 | 191.85 |
| hard | grid | 0.5 | 0.15 | 0.0785 | 0.5721 | 0.6878 | 138.56 |

**Tham số nào quan trọng hơn, và khoảng cách gom cụm nhỏ / lớn gây lỗi gì:**
- **Khoảng cách gom cụm (`cluster_dist`) ảnh hưởng mạnh hơn hẳn ngưỡng mặt đường (`ground_dist`).** Khi cố định `grid` 0.3 m ở `easy` và thay đổi `ground_dist` qua {0.08, 0.15, 0.30} m, P gần như không đổi (0.0692 / 0.0691 / 0.0692), R giữ nguyên 0.8303 và mean IoU chỉ dao động 0.6270–0.6284. Ngược lại, thay đổi `cluster_dist` từ 0.2 m lên 0.5 m làm R giảm từ 0.8748 xuống 0.7604 (ở `hard` giảm mạnh từ 0.7982 xuống 0.5721), trong khi P tăng gần gấp đôi (0.0462 → 0.0851) và mean IoU tăng gấp đôi (0.4114 → 0.8253).
- **Khoảng cách gom cụm quá nhỏ** (`grid` 0.2 m, `dbscan` 0.3 m) gây **chia mảnh (over-segmentation)**: một chiếc xe bị tách thành nhiều cụm nhỏ rời rạc. Hệ quả là tăng `FP near_object` (làm P tụt xuống ~0.045–0.061) và hộp khớp cho từng mảnh quá nhỏ so với xe thật (mean IoU tụt xuống ~0.41 ở `easy`, ~0.31–0.33 ở `hard`), dù R cao hơn vì chỉ cần một mảnh gần tâm là khớp được.
- **Khoảng cách gom cụm quá lớn** (`grid` 0.5 m, `dbscan` 0.8 m) gây **gộp cụm (under-segmentation / merging)**: các xe đỗ hoặc chạy gần nhau, hoặc xe gần cột/vật cản, bị nối thành một cụm lớn duy nhất, dẫn đến tăng `FN box_or_merge` và `FN size_filter` (R giảm mạnh, nhất là ở cảnh đông `hard` còn ~0.57–0.58). Đổi lại, các cụm đơn lẻ còn sống sót chứa đủ điểm hơn nên mean IoU cao (0.8232–0.8253 ở `easy`, 0.6773–0.6878 ở `hard`) và tổng số cụm rác giảm nên P tăng.

## 3. Grid và DBSCAN

So sánh ở các cấu hình gần nhau (`ground_dist = 0.15 m`, trung bình trên seed 0–4 từ `results.json["sweep"]["mean_over_seeds"]`):

| Thuật toán | Mức | Khoảng cách (m) | P | R | mean IoU | ms/frame |
|---|---|---|---|---|---|---|
| grid | easy | 0.3 | 0.0691 | 0.8303 | 0.6281 | 110.33 |
| dbscan | easy | 0.5 | 0.0752 | 0.8229 | 0.6708 | 405.63 |
| grid | easy | 0.5 | 0.0851 | 0.7604 | 0.8253 | 97.82 |
| dbscan | easy | 0.8 | 0.0874 | 0.7909 | 0.8232 | 540.88 |
| grid | hard | 0.3 | 0.0736 | 0.7101 | 0.4824 | 174.27 |
| dbscan | hard | 0.5 | 0.0754 | 0.6986 | 0.5188 | 511.64 |

**Nhận xét:**
- **Tốc độ:** `grid` nhanh hơn `dbscan` khoảng **3–5 lần** trên CPU (110.33 ms so với 405.63 ms ở `easy`, 174.27 ms so với 511.64 ms ở `hard`; ở khoảng cách lớn `grid` 0.5 m còn giảm xuống 97.82 ms vì ít ô hơn, trong khi `dbscan` 0.8 m chậm thêm lên 540.88 ms do truy vấn bán kính lớn hơn trả về nhiều láng giềng hơn).
- **Chất lượng:** Ở mức tương đương (`grid` 0.3 m vs `dbscan` 0.5 m), `dbscan` cho mean IoU và P nhỉnh hơn nhẹ (mIoU 0.6708 vs 0.6281 ở `easy`; 0.5188 vs 0.4824 ở `hard`) nhờ loại bỏ được các điểm nhiễu biên không đạt `min_pts`, trong khi `grid` có R cao hơn một chút (0.8303 vs 0.8229 ở `easy`; 0.7101 vs 0.6986 ở `hard`). Ở bán kính lớn hơn (`grid` 0.5 m vs `dbscan` 0.8 m, `easy`), `dbscan` giữ R tốt hơn (0.7909 vs 0.7604) với mIoU tương đương (~0.823–0.825). Với ràng buộc thời gian thực trên CPU, `grid` có lợi thế rõ rệt về độ trễ.

## 4. L-shape và hộp thẳng trục (AABB)

Số đo từ `results.json["boxes"]` (seed 0–4, cùng tập cụm đầu vào):

| Mức | mean IoU L-shape | mean IoU AABB |
|---|---|---|
| easy | 0.6295 | 0.6075 |
| hard | 0.4809 | 0.4829 |

**Khi nào L-shape không giúp:**
- **Xe gần như thẳng trục toạ độ xe (yaw ≈ 0 hoặc π/2):** Khi xe chạy song song với trục x hoặc y của xe ego, hộp AABB vốn đã khớp sát hướng xe nên L-shape không tạo ra khác biệt đáng kể.
- **Cụm bị nhiễu cao, thưa điểm hoặc chỉ thấy một cạnh/mảnh vỡ (như ở `hard`):** Khi độ lệch chuẩn nhiễu tăng từ 0.02 m (`easy`) lên 0.06 m (`hard`) kèm che khuất mạnh, điểm LiDAR không còn tạo thành góc chữ L sắc nét. Khi chỉ thấy một cạnh phẳng hoặc một đám điểm bị gộp/mảnh vụn, tiêu chí `closeness` dễ chọn góc xoay sai, khiến mean IoU của L-shape thậm chí thấp hơn nhẹ so với AABB (0.4809 so với 0.4829 ở `hard`).
- **Vật thể không có mặt cắt chữ nhật:** Người đi bộ, cột trụ, tán cây không có hai cạnh vuông góc nên khớp L-shape không mang lại lợi thế hình học.

## 5. Lỗi cảm biến

Recall theo loại lỗi trên dữ liệu tổng hợp (`easy`, seed 0–4, từ `results.json["faults"]`):

| Loại lỗi | Mức | TP | FP | FN | Precision | Recall | Giảm Recall | mean IoU |
|---|---|---|---|---|---|---|---|---|
| none | 0.0 | 210 | 2814 | 42 | 0.0694 | 0.8333 | 0.0000 | 0.6295 |
| noise | 0.05 m | 207 | 2927 | 45 | 0.0661 | 0.8214 | 0.0119 | 0.5839 |
| noise | 0.10 m | 199 | 2911 | 53 | 0.0640 | 0.7897 | 0.0437 | 0.5141 |
| noise | 0.20 m | 160 | 2702 | 92 | 0.0559 | 0.6349 | 0.1984 | 0.3704 |
| dropout | 0.25 | 209 | 3026 | 43 | 0.0646 | 0.8294 | 0.0040 | 0.5641 |
| dropout | 0.50 | 186 | 3039 | 66 | 0.0577 | 0.7381 | 0.0952 | 0.4788 |
| dropout | 0.75 | 107 | 1624 | 145 | 0.0618 | 0.4246 | 0.4087 | 0.2945 |
| sector | 90° | 153 | 2084 | 99 | 0.0684 | 0.6071 | 0.2262 | 0.6044 |

**Lỗi nào làm recall giảm mạnh nhất, vì sao:**
- **Mất 75% điểm (`dropout 0.75`)** làm recall giảm mạnh nhất: từ **0.8333 xuống 0.4246** (giảm **0.4087**), đồng thời mean IoU giảm hơn một nửa (từ 0.6295 xuống 0.2945). Nguyên nhân là khi 3/4 số điểm bị rơi ngẫu nhiên, các xe ở xa hoặc bị che khuất vốn ít điểm nay bị đứt gãy thành các mảnh nhỏ không đạt `min_pts = 8` khi gom cụm hoặc co kích thước nhỏ hơn ngưỡng `size_filter`, đồng thời hộp L-shape khớp trên ít điểm bị lệch tâm lớn hơn 2 m.
- Đứng thứ hai là **mất cung 90° (`sector 90`)** (recall giảm 0.2262 xuống 0.6071, mất hẳn ~1/4 không gian quan sát, nhưng mean IoU của các xe còn nhìn thấy vẫn giữ cao ở 0.6044) và **nhiễu Gauss 0.20 m (`noise 0.2`)** (recall giảm 0.1984 xuống 0.6349, mean IoU tụt xuống 0.3704 vì đám mây điểm bị phồng và nhòe, làm hỏng cả lọc mặt đường, gom cụm lẫn khớp hộp).

### Q5b (Bonus C · Cờ tin cậy `reliability_flag`)

Số liệu từ `results.json["reliability"]` và `results/reliability.csv`:
- **Ngưỡng chọn trên dev seeds `[0, 1, 2]`** (hệ số `k = 0.6`, điểm tuning `0.6157`, `nominal_points = 19480.0`):
  - `point_retention`: `degraded = 0.7515`, `unreliable = 0.6000`
  - `ground_inlier_ratio`: `degraded = 0.2824`, `unreliable = 0.2314`
  - `fusion_match_rate`: `degraded = 0.5580`, `unreliable = 0.5580`
- **Tỉ lệ gắn cờ trên held-out seeds `[3, 4]`** (12 khung/điều kiện):

| Điều kiện lỗi | Mức | Dev flagged (0–2) | Held-out flagged (3–4) | Held-out UNRELIABLE |
|---|---|---|---|---|
| none (sạch) | 0.0 | 0.0000 | 0.1667 | 0.1667 |
| noise | 0.05 | 0.1111 | 0.1667 | 0.1667 |
| noise | 0.10 | 0.1111 | 0.1667 | 0.1667 |
| noise | 0.20 | 1.0000 | 1.0000 | 1.0000 |
| dropout | 0.25 | 0.6667 | 0.5000 | 0.1667 |
| dropout | 0.50 | 1.0000 | 1.0000 | 1.0000 |
| dropout | 0.75 | 1.0000 | 1.0000 | 1.0000 |
| sector | 90° | 0.7778 | 0.5833 | 0.3333 |
| extrinsic 0.1 m / 2 deg | 0.1 | 0.3889 | 0.5833 | 0.5833 |
| extrinsic 0.2 m / 5 deg | 0.2 | 0.7778 | 0.9167 | 0.9167 |

- **Tỉ lệ báo động giả trên dữ liệu sạch (held-out seeds 3–4):** `0.1667` trên `easy` (`false_alarm_clean_easy_held`) và `0.3333` trên `hard` (`false_alarm_clean_hard_held`).
- **Nhận xét:** Cờ tin cậy phát hiện **100%** các lỗi nặng gây sụp đổ LiDAR (`noise 0.20 m`, `dropout 0.50`, `dropout 0.75`) và **91.67%** lỗi lệch ngoại tham số lớn (`extrinsic 0.2 m / 5°`, nhờ tín hiệu `fusion_match_rate`), đồng thời bắt được một phần `sector 90°` (58.33%) và `dropout 0.25` (50.00%). Tuy nhiên, cờ không phân biệt rõ lỗi nhẹ (`noise 0.05–0.10 m` bằng mức báo động giả 0.1667) và có tỉ lệ báo động giả khá cao trên cảnh phức tạp (`hard` 33.33%) do biến động tự nhiên của `fusion_match_rate` và số điểm. Do đó đây chỉ là bộ giám sát heuristic hỗ trợ cảnh báo sớm, không phải chứng nhận an toàn.

## 6. Đề xuất cấu hình và rủi ro còn lại

- **Tiêu chí chọn (chỉ dùng seed 0–2):** Chọn cấu hình có **F1 cao nhất** trên tập dev seed `[0, 1, 2]` (F1 tính từ precision trung bình và recall trung bình, phá hòa bằng recall), theo đúng kết quả của `python run_all.py select`.
- **Cấu hình chọn:**
  - `easy`: `dbscan`, `cluster_dist = 0.8 m`, `ground_dist = 0.15 m` (dev seed 0–2: P = 0.0830, R = 0.7745, F1 = 0.1500, mean IoU = 0.8241).
  - `hard`: `grid`, `cluster_dist = 0.5 m`, `ground_dist = 0.15 m` (dev seed 0–2: P = 0.0833, R = 0.6202, F1 = 0.1469, mean IoU = 0.6929).
- **Số đo held-out seed 3–4 (P / R / F1 / mean IoU):**
  - `easy` (`dbscan` 0.8 m, `ground_dist` 0.15 m): P = **0.0941**, R = **0.8154**, F1 = **0.1687**, mean IoU = **0.8220** (468.02 ms/khung).
  - `hard` (`grid` 0.5 m, `ground_dist` 0.15 m): P = **0.0714**, R = **0.5000**, F1 = **0.1250**, mean IoU = **0.6801** (148.78 ms/khung).
- **Một rủi ro còn lại khi đưa lên xe thật:**
  1. **Mặt đường thực tế không phẳng một mặt phẳng duy nhất:** RANSAC một mặt phẳng hoạt động hoàn hảo trên đường phẳng tổng hợp (0 FN ground), nhưng trên đường thật có dốc lên/xuống, mặt đường cong, vỉa hè hoặc gờ giảm tốc, một mặt phẳng toàn cục sẽ hoặc cắt mất phần thấp của vật cản/người đi bộ ở vùng trũng, hoặc để sót dải mặt đường dốc thành vật cản giả gây phanh gấp (cần thay bằng phương pháp tách đa vùng như Patchwork++).
  2. Ngoài ra, precision thô của pipeline cổ điển rất thấp (~0.07–0.09) do không hiểu ngữ nghĩa, dễ bị nhiễu bởi cột/cây, và nếu dựa hoàn toàn vào lọc bằng camera vẫn có thể gặp xung đột cảm biến (như kịch bản "xe ma" trên biển quảng cáo) hoặc độ trễ xử lý vượt chu kỳ quét LiDAR 10 Hz (100 ms) trên CPU yếu.

## 7. Lệch ngoại tham số camera

Tính độ lệch ngang trên mặt đất khi yaw lệch 2° ở khoảng cách 30 m: $\Delta y \approx 30 \cdot \tan(2^\circ) \approx 30 \times 0.034921 \approx 1.0476\text{ m}$.

- Kết quả tính tay (m): 1.0476 m (làm tròn 1.05 m từ $30 \cdot \tan 2^\circ$).
- Số đo thực nghiệm: cấu hình easy (0,1 m, 2°) có lệch pixel trung vị 39.8651 px, IoU 2D 0.4392, fusion recall (fov) 0.5285, fusion precision (fov) 0.7831; cấu hình easy (0,2 m, 5°) có lệch pixel trung vị 97.0848 px, IoU 2D 0.1650, fusion recall (fov) 0.2683, fusion precision (fov) 0.4177.

Bảng đối chiếu đầy đủ một số cấu hình `easy` từ `results/extrinsic.csv`:

| Cấu hình (`dt_m`, `yaw_deg`) | Lệch px trung vị | Lệch px (<20 m) | Lệch px (≥20 m) | mean IoU 2D | Fusion R (fov) | Fusion P (fov) |
|---|---|---|---|---|---|---|
| (0.0 m, 0°) | 0.00 | 0.00 | 0.00 | 1.0000 | 0.7805 | 0.9231 |
| (0.1 m, 0°) | 4.84 | 6.83 | 3.14 | 0.9095 | 0.7805 | 0.9231 |
| (0.2 m, 0°) | 9.68 | 13.64 | 6.27 | 0.8292 | 0.7724 | 0.9135 |
| (0.0 m, 2°) | 34.99 | 34.98 | 34.99 | 0.4788 | 0.5772 | 0.8256 |
| (0.1 m, 2°) | 39.87 | 41.56 | 38.13 | 0.4392 | 0.5285 | 0.7831 |
| (0.2 m, 5°) | 97.08 | 100.65 | 93.72 | 0.1650 | 0.2683 | 0.4177 |

**Vì sao tịnh tiến 0,1–0,2 m ít hại hơn quay 2–5°:**
- Lệch tịnh tiến $\Delta t$ tạo ra dịch chuyển trên ảnh $\Delta u \approx f_x \cdot \Delta t / Z$, **tỉ lệ nghịch với khoảng cách $Z$**: vật càng xa thì lệch pixel càng nhỏ (với `dt = 0.2 m, yaw = 0°`, lệch trung vị giảm từ 13.64 px ở <20 m xuống chỉ còn 6.27 px ở ≥20 m), nên hộp 2D vẫn chồng lấp rất tốt (IoU 2D = 0.8292) và fusion recall gần như giữ nguyên (0.7724 so với 0.7805).
- Ngược lại, lệch góc quay yaw $\Delta \psi$ tạo ra dịch chuyển pixel gần như **không đổi theo khoảng cách**: $\Delta u \approx f_x \tan(\Delta \psi)$ (với $f_x = 1000$: ~35.0 px ở 2° và ~87.5 px ở 5° cho cả vùng <20 m lẫn ≥20 m), đồng nghĩa sai số ngang thực tế trong không gian 3D **tăng tuyến tính theo khoảng cách** ($Z \tan(\Delta \psi)$, đạt 1.05 m ở 30 m với 2° và 2.62 m với 5°). Vì hộp ảnh của xe ở xa vốn có chiều rộng pixel nhỏ, độ lệch cố định 40–97 px đẩy hộp LiDAR chiếu trượt hẳn khỏi hộp camera, làm IoU 2D rơi xuống 0.4392 rồi 0.1650 và phá vỡ bước hợp nhất (recall tụt từ 0.7805 xuống 0.2683).

## 8. Hợp nhất camera và LiDAR

Từ `results/fusion.csv` (phạm vi trong tầm nhìn camera `scope = fov`):
- **`easy` (fov):** precision trước/sau **0.0872 → 0.9231** (FP giảm từ 1089 xuống 8), recall trước/sau **0.8455 → 0.7805** (TP từ 104 xuống 96, FN từ 19 lên 27). Tính trên toàn cảnh (`scope = all`, giữ nguyên hộp ngoài tầm nhìn camera): precision **0.0694 → 0.1044**, recall **0.8333 → 0.8016**.
- **`hard` (fov):** precision trước/sau **0.0972 → 0.9167** (FP giảm từ 1755 xuống 14), recall trước/sau **0.7470 → 0.6087** (TP từ 189 xuống 154, FN từ 64 lên 99). Tính trên toàn cảnh (`scope = all`): precision **0.0737 → 0.1042**, recall **0.7098 → 0.6412**.

**Nhận xét về giả định camera lạc quan:** Camera trong thí nghiệm được giả lập bằng cách chiếu trực tiếp nhãn thật lên ảnh, cộng nhiễu biên Gauss ($\sigma = 4$ px) và bỏ sót ngẫu nhiên 10% (`miss_rate = 0.1`), nhưng **không hề có dương tính giả (0 FP)**. Vì vậy, mức tăng precision ngoạn mục (~0.09 → ~0.92) là **lạc quan** hơn so với bộ phát hiện camera thực tế (vốn có thể nhận nhầm biển quảng cáo, hình phản chiếu, bóng đổ và vẫn có thể bị tấn công frustum). Phần giảm recall (0.0650 ở `easy`, 0.1383 ở `hard`) phản ánh đúng chi phí của hợp nhất lọc giao (AND-like): bất kỳ vật nào bị camera bỏ sót hoặc có hộp chiếu lệch làm IoU 2D < 0.3 đều bị loại bỏ.

**Độ trễ** (`results.json["latency"]`, đo đơn luồng trên Intel Core i3-3217U @ 1.80GHz, 30 khung/cấu hình):

| Thuật toán | Mức | mean (ms) | p50 (ms) | p95 (ms) |
|---|---|---|---|---|
| grid | easy | 163.72 | 151.48 | 327.88 |
| dbscan | easy | 439.87 | 422.89 | 565.81 |
| grid | hard | 192.46 | 192.15 | 230.77 |
| dbscan | hard | 571.57 | 566.31 | 726.29 |

`grid` có độ trễ p50 thấp hơn `dbscan` khoảng 2.8–2.9 lần (151.48 vs 422.89 ms ở `easy`; 192.15 vs 566.31 ms ở `hard`). Bước hợp nhất muộn tiêu tốn trung bình thêm 64.12 ms (p95 = 135.02 ms).

## Bonus (nếu làm)

- **Lựa chọn C · Cờ tin cậy (`reliability_flag`):** Đã cài đặt `reliability_flag` trong `src/av/lidarlab/reliability.py`, vượt qua `tests/test_extensions.py::test_reliability_flag_bonus_c`, chạy `python run_all.py reliability` để chọn ngưỡng trên dev seeds `[0, 1, 2]` và đánh giá trên held-out seeds `[3, 4]`, sinh `src/av/results/reliability.csv` và mục `reliability` trong `src/av/results.json`. Chi tiết ngưỡng, tỉ lệ gắn cờ theo từng loại lỗi và tỉ lệ báo động giả trên dữ liệu sạch (`0.1667` trên `easy`, `0.3333` trên `hard`) đã trình bày đầy đủ ở mục **Q5b**.

## Ghi nhận hỗ trợ

Có sử dụng trợ lý AI để hỗ trợ cài đặt môi trường, đối chiếu công thức hình học cho các TODO 1–8 và Bonus C, chạy kiểm thử tự động và tổng hợp bảng số liệu báo cáo từ `results.json` và `results/*.csv`. Toàn bộ mã nguồn, kết quả thực nghiệm và lập luận đã được kiểm tra độc lập bằng `pytest` và `python verify.py --rerun`.
