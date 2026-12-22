# tokencrop-lab — đặt visual token ở đâu, chính xác từng phân số

Mô phỏng chính xác quy mô nhỏ cơ chế của **Where to Look:
Gradient-Guided Visual Token Allocation in Vision-Language Models**
([arXiv:2612.35462](https://arxiv.org/abs/2612.35462), nộp 21/12/2026).
Chỉ đọc abstract nên đây là **tái dựng tường minh**, không phải tái lập
bài báo: VLM thật được thay bằng một mô hình mật độ token mà mọi độ
chính xác đều là `Fraction` chính xác trên quần thể cảnh liệt kê vét cạn.

Ý tưởng cốt lõi của abstract: khi câu trả lời chỉ được dùng `T` visual
token, một gradient không nhãn trên view mịn 1024 token (view này bị bỏ
đi, câu trả lời không bao giờ thấy) đặt token tốt hơn resize đều và tốt
hơn attention tương đối. Ngân sách chia đôi: view toàn cảnh `T/2` +
một crop vuông `T/2`. Tại `T=256` trên V* (n=95): gradient log-odds
76,8%, uniform 44,2%, attention 63,2%, nhưng tốn 53,3 so 5,3 TFLOP; và
crop gây hại khi ảnh đã vừa `T` (POPE `T=1024` mọi crop, kể cả ngẫu
nhiên/trung tâm, tụt ~4 điểm).

## Mô hình

- View mịn là lưới 32×32 = 1024 ô. Vật đích là patch vuông cạnh `s` ô.
  Token **mật độ** (token/ô) mới phân giải được chi tiết: view toàn
  cảnh mật độ `f·T/1024`, crop cạnh `c` mật độ `(1−f)·T/c²` trong crop.
  Số token hiệu dụng trên vật đích tính từ diện tích chồng lấp chính
  xác; đúng khi đạt ngưỡng `K=2` token và, với câu hỏi ngữ cảnh/vắng
  mặt, view toàn cảnh đủ token tối thiểu của loại câu hỏi.
- Vị trí crop do **bản đồ** trên view mịn quyết định rồi bỏ view đó:
  gradient (điểm = tương phản × liên quan — vật sáng nhưng không liên
  quan bị bỏ qua), attention (điểm = độ sáng — bị vật sáng đánh lừa),
  entropy (điểm = độ không chắc — bị vật giống đánh lừa), cùng
  center/random (kỳ vọng chính xác trên lưới tâm)/oracle/uniform.
- Quần thể cảnh hỗn hợp kiểu V*: `s ∈ {1,2,3}`, tương phản cao/thấp,
  ba loại câu hỏi (chi tiết/ngữ cảnh/vắng mặt), distractor lúc có lúc
  không, sáng/mờ, giống/không giống; trọng số hữu tỉ. Thư viện chuẩn
  thuần, không lấy mẫu cho số liệu chính.

## Phát hiện chính (benchmark 8 bảng, ~13 giây)

- **Thứ tự của abstract tái hiện, độ lớn thì không.** Tại `T=256`:
  gradient 57,42% > attention = entropy 37,50% > uniform 18,75% >
  center = random 4,69%, oracle 75,00%. Khoảng gradient–uniform ở đây
  rộng hơn abstract (76,8 so 44,2) vì ngưỡng token cứng `K=2` biến
  "phân giải vừa đủ" thành vách đứng; cơ chế đặt token thắng resize
  đều thì khớp.
- **Khoảng thắng không đơn điệu theo T.** Gradient thắng ở
  `T=64–256`, **thua uniform ở `T=512`** (61,82% so 75,00%: uniform đủ
  mật độ cho mọi vật, còn crop vẫn mất nửa ngân sách toàn cảnh cho câu
  vắng mặt), thắng lại ở `T=1024` (94,14% so 75,00%), rồi thua hẳn ở
  `T=2048` (94,14% so 100%) khi ảnh vừa ngân sách và chỉ còn lỗi bản
  đồ (tương phản thấp) gây hại. "Crop có ích không" phụ thuộc T nằm ở
  đâu so với hai ngưỡng: mật độ chi tiết và nhu cầu toàn cảnh.
- **Chia đôi của abstract gần tối ưu, nhưng là cao nguyên có vách.**
  `f=1/2` và `5/8` cùng 57,42%; `f≤3/8` tụt 38,28% (câu ngữ cảnh/vắng
  mặt thiếu token toàn cảnh), `f=3/4` còn 43,07% (crop đói token),
  `f=1` (uniform) 18,75%. Tỉ lệ chia đúng là tỉ lệ vừa đủ cho nhu cầu
  toàn cảnh của loại câu hỏi khó nhất còn muốn trả lời.
- **Crop nhỏ thắng crop lớn, cho tới khi bản đồ lệch.** Cạnh crop
  `c=2–8` cùng 57,42%, `c=10–16` còn 43,07%, `c=24` còn 15,23% (pha
  loãng mật độ); random thì ngược lại, thích crop lớn (1,17% ở `c=2`
  lên 10,77% ở `c=16`, bao phủ). Nhưng lệch tâm bản đồ `d=6` ô giết
  mọi `c≤8` (0%) trong khi `c=12` vẫn 100%: crop lớn là bảo hiểm cho
  lỗi định vị, trả bằng mật độ.
- **Ảnh đã vừa ngân sách thì mọi crop đều hại, bằng nhau.** Lưới 16×16
  (256 ô), `T=256`: uniform 100%, gradient = center = random = oracle
  cùng 75,00% — đúng định tính POPE của abstract, và ở đây thấy rõ cơ
  chế: thiệt hại không đến từ đặt sai chỗ (oracle cũng mất) mà từ việc
  **cắt đôi view toàn cảnh**; câu vắng mặt cần toàn cảnh nguyên vẹn.
  Ngược lại `T=64` trên cùng lưới, gradient 50% so uniform 0%.
- **Bản đồ gradient có vách sụp, không suy giảm trơn.** Tương phản vật
  đích trên đỉnh nhiễu nền `1/4`: gradient 100%; dưới đỉnh (`1/5`):
  6,25%. Distractor liên quan tới mức điểm gradient vượt vật đích
  (hệ số liên quan `3/2`): 100% → 0%. Attention và entropy sụp theo
  trục khác nhau: sáng-nhưng-không-giống giết attention (0%) mà
  entropy vẫn 100%, mờ-nhưng-giống thì ngược lại — hai bản đồ "rẻ"
  này hỏng ở hai chế độ đối ngược, gradient hỏng ở chế độ thứ ba
  (tương phản thấp / liên quan giả).
- **Đặt token thắng dưới trần token, thua dưới trần FLOP.** Chi phí
  `n + n²/256`: gradient `T=256` tốn 5.632 đơn vị (11,00× uniform,
  gần tỉ lệ 53,3/5,3 ≈ 10× của abstract) đạt 57,42%; uniform `T=512`
  chỉ tốn 1.536 đạt 75,00%. Nếu ràng buộc thật là FLOP chứ không phải
  số token câu trả lời được thấy (KV cache/context), mua thêm token
  đều rẻ hơn mua bản đồ đặt token — phương pháp chỉ đáng khi trần
  token là ràng buộc cứng.
- **Một crop không trả lời được câu hai vật.** Hai vật đích `s=3` đối
  xứng tâm: uniform 100%, gradient = oracle 0% — crop phân giải một
  vật, vật còn lại chỉ còn mật độ toàn cảnh đã cắt đôi. Ngân sách
  chia cho một crop duy nhất là giả định một-vật ngầm.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test, ~1,5 giây
python3 -m benchmarks.bench             # 8 bảng, ~13 giây
```

## Giới hạn

Chỉ đọc abstract; ngưỡng `K=2` token, điểm bản đồ dạng đỉnh ứng viên,
nhu cầu token toàn cảnh theo loại câu hỏi và chi phí `n + n²/256` đều
là lựa chọn tái dựng, không phải số liệu của bài báo. Không có VLM,
ảnh hay câu hỏi thật; độ chính xác tuyệt đối không so được với
76,8/44,2/63,2 của abstract, chỉ so được thứ tự và cơ chế.

## English summary

Exact small-scale reconstruction of gradient-guided visual token
allocation (arXiv:2612.35462, abstract only). A 32×32 fine grid, a
token budget split between a global view and one square crop placed by
a discarded fine-view map (gradient / attention / entropy / center /
random / oracle / uniform), and exact `Fraction` accuracies over an
enumerated scene population. The abstract's ordering reproduces at
T=256 (gradient 57.42% > attention 37.50% > uniform 18.75%), but the
win is non-monotone in T (uniform wins at T=512 and T=2048), the
half split is a plateau with cliffs, oversized crops dilute while
undersized crops cannot absorb localisation error, every crop hurts
equally once the image fits the budget (oracle included — the harm is
halving the global view, not misplacement), gradient maps collapse at
a contrast cliff rather than degrading smoothly, placement wins under
a token cap but loses under a FLOP cap (uniform T=512 is cheaper and
better than gradient T=256), and a single crop cannot answer
two-object questions.
