# 🔬 PHÂN TÍCH SÂU: ĐIỂM NGHẼN SELF-ATTENTION & CÁC BIẾN THỂ TRANSFORMER
## Hướng Nghiên Cứu Cho Time Series Forecasting

---

# PHẦN 1: ĐIỂM NGHẼN TÍNH TOÁN CỦA SELF-ATTENTION

## 1.1 Vấn Đề Cốt Lõi: Quadratic Complexity

Như đã học từ Transformer Explainer, công thức Self-Attention là:

```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

**Phân tích độ phức tạp:**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    COMPUTATIONAL BOTTLENECK ANALYSIS                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Input: Sequence length = n, Embedding dimension = d                        │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  STEP 1: Compute Q × K^T                                            │   │
│  │                                                                      │   │
│  │  Q ∈ ℝ^(n × d)    K^T ∈ ℝ^(d × n)                                   │   │
│  │           ↓              ↓                                           │   │
│  │       ╔════════════════════════╗                                    │   │
│  │       ║  Attention Matrix A    ║                                    │   │
│  │       ║     n × n elements     ║  ← BOTTLENECK!                     │   │
│  │       ║                        ║                                    │   │
│  │       ║  Time: O(n² × d)       ║                                    │   │
│  │       ║  Space: O(n²)          ║                                    │   │
│  │       ╚════════════════════════╝                                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  STEP 2: Softmax (row-wise)                                         │   │
│  │                                                                      │   │
│  │  Cần lưu toàn bộ n² elements để compute softmax                     │   │
│  │  Time: O(n²)                                                        │   │
│  │  Space: O(n²)  ← Phải giữ full matrix trong memory!                 │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  STEP 3: A × V                                                      │   │
│  │                                                                      │   │
│  │  A ∈ ℝ^(n × n)    V ∈ ℝ^(n × d)                                     │   │
│  │                                                                      │   │
│  │  Time: O(n² × d)                                                    │   │
│  │  Space: O(n × d)                                                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ═══════════════════════════════════════════════════════════════════════   │
│  TỔNG KẾT:                                                                  │
│      Time Complexity:  O(n² × d)                                           │
│      Space Complexity: O(n² + n×d) ≈ O(n²) khi n >> d                      │
│  ═══════════════════════════════════════════════════════════════════════   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 1.2 Tác Động Thực Tế Của O(n²)

### Bảng So Sánh Memory Usage

| Sequence Length (n) | Attention Matrix Size | Memory (FP32) | Thời Gian Tương Đối |
|---------------------|----------------------|---------------|---------------------|
| 512 (BERT) | 262,144 | ~1 MB | 1× |
| 1,024 (GPT-2) | 1,048,576 | ~4 MB | 4× |
| 2,048 | 4,194,304 | ~16 MB | 16× |
| 4,096 | 16,777,216 | ~64 MB | 64× |
| 8,192 | 67,108,864 | ~256 MB | 256× |
| 16,384 | 268,435,456 | ~1 GB | 1,024× |
| 32,768 | 1,073,741,824 | ~4 GB | 4,096× |
| **100,000** (Long doc) | **10 billion** | **~40 GB** | **~38,000×** |

> **Nhận xét**: Với chuỗi dài 100K tokens (một cuốn sách), chỉ riêng attention matrix đã cần 40GB memory - vượt quá khả năng của hầu hết GPU!

### Visualization: Sự Tăng Trưởng Bậc Hai

```
Memory/Time
    │
    │                                              ╱
    │                                           ╱
    │                                        ╱
    │                                     ╱      O(n²) - Vanilla Transformer
    │                                  ╱
    │                               ╱
    │                           ╱
    │                       ╱
    │                   ╱
    │               ╱
    │           ╱
    │       ╱ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─   O(n log n) - Sparse/Informer
    │   ╱ ════════════════════════════════  O(n) - Linear Attention/Performer
    │╱
    └──────────────────────────────────────────────────► Sequence Length (n)
        512   1K    2K    4K    8K   16K   32K   64K
```

## 1.3 Ba Điểm Nghẽn Chính

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      THREE MAJOR BOTTLENECKS                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ╔═══════════════════════════════════════════════════════════════════════╗ │
│  ║ 1. MEMORY BOTTLENECK                                                  ║ │
│  ╠═══════════════════════════════════════════════════════════════════════╣ │
│  ║                                                                       ║ │
│  ║  • Phải materialize full n×n attention matrix                        ║ │
│  ║  • GPU memory giới hạn (A100: 80GB, V100: 32GB)                      ║ │
│  ║  • Batch size phải giảm khi sequence dài                             ║ │
│  ║  • OOM (Out of Memory) errors phổ biến                               ║ │
│  ║                                                                       ║ │
│  ╚═══════════════════════════════════════════════════════════════════════╝ │
│                                                                             │
│  ╔═══════════════════════════════════════════════════════════════════════╗ │
│  ║ 2. COMPUTATION BOTTLENECK                                             ║ │
│  ╠═══════════════════════════════════════════════════════════════════════╣ │
│  ║                                                                       ║ │
│  ║  • Matrix multiplication QK^T: O(n²d) FLOPs                          ║ │
│  ║  • Softmax normalization: O(n²) operations                           ║ │
│  ║  • GPU utilization không tối ưu do memory bandwidth                  ║ │
│  ║  • Training time tăng quadratically                                  ║ │
│  ║                                                                       ║ │
│  ╚═══════════════════════════════════════════════════════════════════════╝ │
│                                                                             │
│  ╔═══════════════════════════════════════════════════════════════════════╗ │
│  ║ 3. I/O BOTTLENECK (Memory Bandwidth)                                  ║ │
│  ╠═══════════════════════════════════════════════════════════════════════╣ │
│  ║                                                                       ║ │
│  ║  • HBM (High Bandwidth Memory) ↔ SRAM transfers                      ║ │
│  ║  • Attention là memory-bound, không compute-bound                    ║ │
│  ║  • Đọc/ghi n² elements nhiều lần qua các layers                      ║ │
│  ║  • Flash Attention giải quyết phần này                               ║ │
│  ║                                                                       ║ │
│  ╚═══════════════════════════════════════════════════════════════════════╝ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 1.4 Tại Sao Softmax Gây Khó Khăn?

```
Vấn đề: Softmax yêu cầu biết TẤT CẢ values trong một row trước khi normalize

softmax(x_i) = exp(x_i) / Σⱼ exp(x_j)
                         ↑
               Cần sum toàn bộ row!

Điều này có nghĩa:
┌────────────────────────────────────────────────────────────────────┐
│                                                                    │
│  1. Không thể compute từng element độc lập                        │
│     → Khó parallelize theo từng output element                    │
│                                                                    │
│  2. Phải lưu intermediate results                                 │
│     → Memory O(n²) là bắt buộc cho vanilla softmax                │
│                                                                    │
│  3. Numerical stability cần max subtraction                       │
│     → Thêm một pass qua data: exp(x_i - max(x))                   │
│                                                                    │
│  4. Không thể approximate dễ dàng                                 │
│     → exp() là non-linear, khó decompose                          │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘
```

---

# PHẦN 2: SO SÁNH CÁC BIẾN THỂ EFFICIENT TRANSFORMER

## 2.1 Taxonomy Các Phương Pháp Giải Quyết

```
                         EFFICIENT ATTENTION METHODS
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          │                         │                         │
    ┌─────▼─────┐           ┌───────▼───────┐         ┌───────▼───────┐
    │  SPARSE   │           │    LOW-RANK   │         │    KERNEL     │
    │ ATTENTION │           │ APPROXIMATION │         │ APPROXIMATION │
    └─────┬─────┘           └───────┬───────┘         └───────┬───────┘
          │                         │                         │
    ┌─────┴─────┐           ┌───────┴───────┐         ┌───────┴───────┐
    │• Longformer│          │• Linformer    │         │• Performer    │
    │• BigBird   │          │• Nyströmformer│         │• Linear Trans.│
    │• Sparse T. │          │               │         │• RFA          │
    └────────────┘          └───────────────┘         └───────────────┘
          │                         │                         │
          │                         │                         │
    ┌─────▼─────────────────────────▼─────────────────────────▼─────┐
    │                      INFORMER                                 │
    │              (Hybrid: Sparse + Probabilistic)                 │
    └───────────────────────────────────────────────────────────────┘
```

## 2.2 Bảng So Sánh Chi Tiết

### 2.2.1 Complexity Comparison

| Model | Time Complexity | Space Complexity | Approach |
|-------|-----------------|------------------|----------|
| **Vanilla Transformer** | O(n²d) | O(n² + nd) | Full attention |
| **Longformer** | O(n × w) | O(n × w) | Sliding window + global |
| **Informer** | O(n log n) | O(n log n) | ProbSparse attention |
| **Performer** | O(nd²) ≈ O(n) | O(nd) | Kernel approximation |
| **Linformer** | O(nk) | O(nk) | Low-rank projection |

*Trong đó: n = sequence length, d = dimension, w = window size, k = projection dim*

### 2.2.2 Chi Tiết Từng Model

---

## 2.3 LONGFORMER: Sparse Attention với Sliding Window

### Ý Tưởng Chính
Quan sát: Trong nhiều task, mỗi token chủ yếu cần attend đến các token **lân cận** + một số **global tokens**.

### Kiến Trúc Attention

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     LONGFORMER ATTENTION PATTERNS                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  (a) Full Attention (Vanilla)    (b) Sliding Window        (c) Dilated     │
│                                                                             │
│      ████████████                    ███░░░░░░░░░            █░█░█░░░░░░░   │
│      ████████████                    ░███░░░░░░░░            ░█░█░█░░░░░░   │
│      ████████████                    ░░███░░░░░░░            ░░█░█░█░░░░░   │
│      ████████████                    ░░░███░░░░░░            ░░░█░█░█░░░░   │
│      ████████████                    ░░░░███░░░░░            ░░░░█░█░█░░░   │
│      ████████████                    ░░░░░███░░░░            ░░░░░█░█░█░░   │
│      ████████████                    ░░░░░░███░░░            ░░░░░░█░█░█░   │
│      ████████████                    ░░░░░░░███░░            ░░░░░░░█░█░█   │
│                                                                             │
│      O(n²)                           O(n × w)                O(n × w)       │
│                                                                             │
│  (d) Global + Sliding Window (Longformer's Actual Pattern)                  │
│                                                                             │
│      ████████████  ← Global tokens (attend to all)                          │
│      █░███░░░░░░░                                                           │
│      █░░███░░░░░░                                                           │
│      █░░░███░░░░░  ← Local window attention                                 │
│      █░░░░███░░░░                                                           │
│      █░░░░░███░░░                                                           │
│      █░░░░░░███░░                                                           │
│      ████████████  ← Global tokens                                          │
│                                                                             │
│      Complexity: O(n × (w + g))  where g = số global tokens                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Công Thức

```
Attention Pattern:
- Local window: |i - j| ≤ w/2
- Global tokens: hand-picked (e.g., [CLS], question tokens in QA)
- Dilated (optional): |i - j| mod d = 0, với d = dilation factor

Complexity Analysis:
- Mỗi token attend đến ~w local + g global tokens
- Total: O(n × (w + g)) thay vì O(n²)
- Với w=256, g=4, n=4096: speedup ~8x
```

### Ưu/Nhược Điểm

| ✅ Ưu điểm | ❌ Nhược điểm |
|-----------|--------------|
| Giữ được local context tốt | Cần design global tokens manually |
| Hiệu quả cho document-level tasks | Fixed pattern, không adaptive |
| Đơn giản implement | Miss long-range dependencies nếu w nhỏ |
| Proven trên NLP benchmarks | Không tối ưu cho mọi domain |

---

## 2.4 INFORMER: ProbSparse Attention cho Time Series

### Ý Tưởng Chính
Quan sát: Trong attention matrix, hầu hết entries gần zero sau softmax. Chỉ một số ít query-key pairs có attention score cao → **Sparsity Hypothesis**.

### ProbSparse Self-Attention

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    INFORMER: PROBSPARSE ATTENTION                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  STEP 1: Measure Query "Spikiness"                                          │
│  ═══════════════════════════════════                                        │
│                                                                             │
│  Giả thuyết: Query có attention distribution "spiky" (không uniform)        │
│             mang nhiều thông tin hơn                                        │
│                                                                             │
│  Spikiness measure M(qᵢ, K):                                                │
│                                                                             │
│       M(qᵢ, K) = max_j(qᵢkⱼᵀ/√d) - (1/L_K)Σⱼ(qᵢkⱼᵀ/√d)                     │
│                     ↑                      ↑                                │
│                 max score              mean score                           │
│                                                                             │
│  → High M = spiky distribution = informative query                          │
│  → Low M = uniform distribution = less informative                          │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  STEP 2: Select Top-u Queries                                               │
│  ═══════════════════════════════                                            │
│                                                                             │
│       u = c × ln(L_Q)  where c is a constant (hyperparameter)               │
│                                                                             │
│       Chỉ những queries có M cao nhất mới được full attention               │
│       Các queries khác được gán mean value                                  │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │    All Queries (n)                                                   │   │
│  │    ┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐                        │   │
│  │    │ q₁│ q₂│ q₃│ q₄│ q₅│ q₆│ q₇│ q₈│ q₉│q₁₀│                        │   │
│  │    └───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘                        │   │
│  │          │       │           │                                       │   │
│  │          ▼       ▼           ▼                                       │   │
│  │    ┌─────────────────────────────┐                                   │   │
│  │    │  Top-u queries (u ≈ log n)  │  → Full attention computation    │   │
│  │    │       q₂, q₄, q₈            │                                   │   │
│  │    └─────────────────────────────┘                                   │   │
│  │                                                                      │   │
│  │    Remaining queries → Copy mean of V                                │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  Complexity: O(n log n) thay vì O(n²)                                      │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  STEP 3: Self-Attention Distilling                                          │
│  ═══════════════════════════════════                                        │
│                                                                             │
│  Trong Encoder, giảm sequence length qua các layer:                         │
│                                                                             │
│        Layer 1: n tokens                                                    │
│             ↓   Conv1D + MaxPool (stride=2)                                 │
│        Layer 2: n/2 tokens                                                  │
│             ↓   Conv1D + MaxPool (stride=2)                                 │
│        Layer 3: n/4 tokens                                                  │
│             ↓                                                               │
│           ...                                                               │
│                                                                             │
│  → Giảm memory footprint trong deep layers                                  │
│  → Focus vào dominant features                                              │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Generative Decoder

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    INFORMER: GENERATIVE DECODER                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Problem với autoregressive decoding:                                       │
│  - Dự đoán step-by-step: y₁ → y₂ → y₃ → ... → yₜ                           │
│  - Error accumulation: lỗi nhỏ ở step đầu → lỗi lớn ở step cuối            │
│  - Slow inference: O(T) sequential steps                                    │
│                                                                             │
│  Informer's Solution: Direct Multi-Step (DMS) Prediction                    │
│  ───────────────────────────────────────────────────────                    │
│                                                                             │
│      Input: [x₁, x₂, ..., xₙ, START, 0, 0, ..., 0]                         │
│              ↑ Historical      ↑ Placeholder tokens                         │
│                                                                             │
│             ┌──────────────────────────────────────┐                        │
│             │         Single Forward Pass          │                        │
│             │    (không cần autoregressive loop)   │                        │
│             └──────────────────────────────────────┘                        │
│                              ↓                                              │
│      Output: [ŷ₁, ŷ₂, ŷ₃, ..., ŷₜ]                                         │
│              ↑ All predictions at once!                                     │
│                                                                             │
│  Benefits:                                                                  │
│  • No error accumulation                                                    │
│  • O(1) inference steps (parallelized)                                     │
│  • Better for long-horizon forecasting                                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Ưu/Nhược Điểm Informer

| ✅ Ưu điểm | ❌ Nhược điểm |
|-----------|--------------|
| Thiết kế riêng cho Time Series | Complexity O(n log n), không truly linear |
| Generative decoder tránh error accumulation | Sampling strategy phụ thuộc hyperparameter c |
| Self-attention distilling giảm memory | Có thể miss important queries |
| SOTA trên nhiều TS benchmarks | Phức tạp hơn vanilla Transformer |

---

## 2.5 PERFORMER: Linear Attention via Kernel Trick

### Ý Tưởng Chính
Quan sát: Softmax attention có thể được viết dưới dạng **kernel function**. Nếu approximate kernel bằng random features → có thể đổi thứ tự phép nhân để đạt O(n).

### FAVOR+ Algorithm

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PERFORMER: FAVOR+ MECHANISM                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  VANILLA ATTENTION (Quadratic):                                             │
│  ══════════════════════════════                                             │
│                                                                             │
│       Attention = softmax(QK^T/√d) × V                                      │
│                         ↑                                                   │
│                     n×n matrix                                              │
│                                                                             │
│       Computation order: (Q × K^T) × V                                      │
│                           ↑                                                 │
│                       O(n²d) + O(n²d) = O(n²d)                              │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  KEY INSIGHT: Kernel Decomposition                                          │
│  ═══════════════════════════════════                                        │
│                                                                             │
│  exp(qᵢᵀkⱼ/√d) ≈ φ(qᵢ)ᵀ φ(kⱼ)                                              │
│                   ↑      ↑                                                  │
│               Random Feature Maps                                           │
│                                                                             │
│  Trong đó φ: ℝᵈ → ℝʳ là feature map sao cho:                                │
│                                                                             │
│       𝔼[φ(q)ᵀφ(k)] = exp(qᵀk) / exp(‖q‖²/2) / exp(‖k‖²/2)                  │
│                     ≈ softmax kernel (sau normalization)                    │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  FAVOR+ Feature Map:                                                        │
│  ════════════════════                                                       │
│                                                                             │
│       φ(x) = (1/√r) × exp(-‖x‖²/2) × [exp(ω₁ᵀx), exp(ω₂ᵀx), ..., exp(ωᵣᵀx)]│
│                                        ↑                                    │
│                          Orthogonal random vectors ωᵢ ~ N(0, I)             │
│                                                                             │
│  Positive random features (PRF) đảm bảo:                                    │
│  • Non-negative approximation (important for attention)                     │
│  • Unbiased estimation                                                      │
│  • Low variance với orthogonal ω                                            │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  REORDERING COMPUTATION:                                                    │
│  ═══════════════════════                                                    │
│                                                                             │
│  Thay vì:  (Q' × K'ᵀ) × V    →  O(n²r) + O(n²d)  (vẫn quadratic!)          │
│                                                                             │
│  Đổi thành: Q' × (K'ᵀ × V)   →  O(nrd) + O(nrd) = O(nrd)  (LINEAR!)        │
│                   ↑                                                         │
│               r×d matrix                                                    │
│              (r << n thường)                                                │
│                                                                             │
│  Visualization:                                                             │
│                                                                             │
│    VANILLA:                           PERFORMER:                            │
│    Q'(n×r) × K'ᵀ(r×n) → A(n×n)       K'ᵀ(r×n) × V(n×d) → S(r×d)           │
│    A(n×n) × V(n×d) → Out(n×d)        Q'(n×r) × S(r×d) → Out(n×d)           │
│                                                                             │
│    Space: O(n²)                       Space: O(rd) = O(d²) ≈ O(1) w.r.t n  │
│    Time: O(n²d)                       Time: O(nrd) ≈ O(nd²) ≈ O(n)         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Causal (Unidirectional) Attention

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    CAUSAL ATTENTION TRONG PERFORMER                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Vấn đề: Với decoder, token i chỉ attend đến tokens j ≤ i                  │
│                                                                             │
│  Giải pháp: Prefix-Sum Computation                                          │
│                                                                             │
│       Sᵢ = Σⱼ≤ᵢ φ(kⱼ)ᵀvⱼ       (cumulative sum)                            │
│       Zᵢ = Σⱼ≤ᵢ φ(kⱼ)          (normalizer)                                │
│                                                                             │
│       Outputᵢ = φ(qᵢ)ᵀSᵢ / φ(qᵢ)ᵀZᵢ                                        │
│                                                                             │
│  Điều này cho phép:                                                         │
│  • Update Sᵢ, Zᵢ incrementally: Sᵢ = Sᵢ₋₁ + φ(kᵢ)ᵀvᵢ                       │
│  • Vẫn giữ O(n) complexity                                                  │
│  • Compatible với autoregressive generation                                 │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Ưu/Nhược Điểm Performer

| ✅ Ưu điểm | ❌ Nhược điểm |
|-----------|--------------|
| True linear complexity O(n) | Approximation có variance |
| Không cần sparse patterns | Cần chọn r (num random features) phù hợp |
| General purpose, không domain-specific | Có thể kém hơn exact attention với short sequences |
| Strong theoretical guarantees | Orthogonal features cần compute cost upfront |
| Compatible với causal attention | Chưa proven SOTA trên nhiều tasks |

---

## 2.6 So Sánh Tổng Hợp

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    COMPREHENSIVE COMPARISON                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┬────────────┬────────────┬────────────┬────────────┐       │
│  │   Aspect    │ Longformer │  Informer  │ Performer  │  Vanilla   │       │
│  ├─────────────┼────────────┼────────────┼────────────┼────────────┤       │
│  │ Time        │ O(n×w)     │ O(n log n) │ O(n)       │ O(n²)      │       │
│  │ Space       │ O(n×w)     │ O(n log n) │ O(n)       │ O(n²)      │       │
│  │ Approach    │ Sparse     │ Sparse+    │ Kernel     │ Full       │       │
│  │             │ patterns   │ Probabilist│ Approx     │ Attention  │       │
│  │ Global view │ Via global │ Top queries│ Approximate│ Full       │       │
│  │             │ tokens     │ only       │ all        │            │       │
│  │ Best for    │ Documents, │ Time Series│ Long seq,  │ Short seq  │       │
│  │             │ QA         │ Forecasting│ Proteins   │ General    │       │
│  │ Accuracy    │ Near exact │ Good       │ Approx     │ Exact      │       │
│  │ Ease of use │ Medium     │ Medium     │ Easy       │ Easy       │       │
│  └─────────────┴────────────┴────────────┴────────────┴────────────┘       │
│                                                                             │
│  SPEED COMPARISON (relative to Vanilla at 4K sequence):                     │
│                                                                             │
│  Performer:  ████████████████████████████████████████  5.7× faster          │
│  Linformer:  ███████████████████████████████████████   5.5× faster          │
│  Longformer: █████████████████████████                 3.0× faster          │
│  Informer:   ███████████████████████                   2.8× faster          │
│  Vanilla:    ██████████                                1.0× (baseline)      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# PHẦN 3: HƯỚNG NGHIÊN CỨU CHO TIME SERIES FORECASTING

## 3.1 Landscape Hiện Tại (2024-2025)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│              TIME SERIES TRANSFORMER EVOLUTION                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  2020 ─────────────────────────────────────────────────────────────────→    │
│    │                                                                        │
│    ├── Informer (AAAI'21 Best Paper)                                       │
│    │   └── ProbSparse attention, generative decoder                        │
│    │                                                                        │
│  2021 ─────────────────────────────────────────────────────────────────→    │
│    │                                                                        │
│    ├── Autoformer                                                          │
│    │   └── Auto-correlation mechanism, decomposition                       │
│    │                                                                        │
│    ├── Pyraformer                                                          │
│    │   └── Pyramidal attention for multi-scale                             │
│    │                                                                        │
│  2022 ─────────────────────────────────────────────────────────────────→    │
│    │                                                                        │
│    ├── FEDformer                                                           │
│    │   └── Frequency-enhanced decomposition                                │
│    │                                                                        │
│    ├── Non-stationary Transformer                                          │
│    │   └── Handle distribution shift                                       │
│    │                                                                        │
│    ├── 🔥 "Are Transformers Effective for TS?" (DLinear paper)             │
│    │   └── Simple linear models beat complex Transformers!                 │
│    │                                                                        │
│  2023 ─────────────────────────────────────────────────────────────────→    │
│    │                                                                        │
│    ├── PatchTST                                                            │
│    │   └── Patch-based tokenization, channel independence                  │
│    │                                                                        │
│    ├── Crossformer                                                         │
│    │   └── Cross-dimension dependency                                      │
│    │                                                                        │
│    ├── TimesNet                                                            │
│    │   └── 2D variation modeling                                           │
│    │                                                                        │
│  2024 ─────────────────────────────────────────────────────────────────→    │
│    │                                                                        │
│    ├── iTransformer                                                        │
│    │   └── Inverted: variates as tokens, time in MLP                       │
│    │                                                                        │
│    ├── Time-LLM, Chronos, Moirai                                           │
│    │   └── Foundation models for time series                               │
│    │                                                                        │
│    ├── Mamba4Cast                                                          │
│    │   └── State-space models replacing attention                          │
│    │                                                                        │
│  2025 ─────────────────────────────────────────────────────────────────→    │
│    │                                                                        │
│    └── Current research frontiers...                                       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 3.2 Các Hướng Nghiên Cứu Đề Xuất

### 🔬 Hướng 1: Tokenization Strategies cho Time Series

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    TOKENIZATION RESEARCH DIRECTIONS                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Hiện trạng: 3 strategies chính                                            │
│                                                                             │
│  (a) Point-wise: Mỗi time step = 1 token                                   │
│      ┌───┬───┬───┬───┬───┬───┬───┬───┐                                     │
│      │t₁ │t₂ │t₃ │t₄ │t₅ │t₆ │t₇ │t₈ │                                     │
│      └───┴───┴───┴───┴───┴───┴───┴───┘                                     │
│      ❌ Kém hiệu quả, attention quá fine-grained                           │
│                                                                             │
│  (b) Patch-wise: Group time steps → 1 token (PatchTST)                     │
│      ┌───────────┬───────────┬───────────┐                                 │
│      │ t₁t₂t₃t₄  │ t₅t₆t₇t₈  │ t₉t₁₀t₁₁t₁₂│                               │
│      └───────────┴───────────┴───────────┘                                 │
│      ✅ Reduce sequence length, capture local patterns                     │
│                                                                             │
│  (c) Variate-wise: Mỗi biến = 1 token (iTransformer)                       │
│      ┌────────────────────────────────────┐                                │
│      │ Variable 1: [t₁, t₂, ..., tₙ]      │ → Token 1                      │
│      │ Variable 2: [t₁, t₂, ..., tₙ]      │ → Token 2                      │
│      │ Variable 3: [t₁, t₂, ..., tₙ]      │ → Token 3                      │
│      └────────────────────────────────────┘                                │
│      ✅ Capture cross-variate correlations                                 │
│                                                                             │
│  ═══════════════════════════════════════════════════════════════════════   │
│  RESEARCH OPPORTUNITIES:                                                    │
│  ═══════════════════════════════════════════════════════════════════════   │
│                                                                             │
│  1. Adaptive Patching                                                       │
│     - Patch size thay đổi theo data characteristics                        │
│     - Learn optimal patch boundaries từ data                               │
│     - Multi-scale patching (hierarchical)                                  │
│                                                                             │
│  2. Hybrid Tokenization                                                     │
│     - Kết hợp patch-wise + variate-wise                                    │
│     - Dual-branch architecture                                             │
│                                                                             │
│  3. Semantic Tokenization                                                   │
│     - Learn meaningful "events" từ time series                             │
│     - Anomaly-aware tokenization                                           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 🔬 Hướng 2: Efficient Attention cho Long-Horizon Forecasting

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    EFFICIENT ATTENTION RESEARCH                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Problem: Long-term forecasting cần:                                        │
│  • Long lookback window (nhiều historical context)                          │
│  • Long prediction horizon (forecast xa)                                    │
│  → Sequence rất dài, O(n²) trở nên prohibitive                             │
│                                                                             │
│  ═══════════════════════════════════════════════════════════════════════   │
│  RESEARCH OPPORTUNITIES:                                                    │
│  ═══════════════════════════════════════════════════════════════════════   │
│                                                                             │
│  1. Temporal Sparse Attention                                               │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │ Idea: Attend theo temporal patterns thay vì fixed patterns      │    │
│     │                                                                  │    │
│     │ • Periodic attention: attend đến same time in past cycles       │    │
│     │   (e.g., same hour yesterday, same day last week)               │    │
│     │                                                                  │    │
│     │ • Trend attention: attend đến trend-aligned points              │    │
│     │                                                                  │    │
│     │ • Event-driven attention: attend đến past similar events        │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│  2. Frequency-Domain Attention                                              │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │ Idea: Compute attention trong frequency domain                   │    │
│     │                                                                  │    │
│     │ x(t) ──→ FFT ──→ X(f) ──→ Attention ──→ IFFT ──→ y(t)          │    │
│     │                                                                  │    │
│     │ Benefits:                                                        │    │
│     │ • Sparser representation (most energy in few frequencies)       │    │
│     │ • Natural periodicity capture                                   │    │
│     │ • Convolution = multiplication in frequency domain              │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│  3. State-Space Model Integration (SSM/Mamba)                              │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │ Idea: Replace attention với selective state-space layers        │    │
│     │                                                                  │    │
│     │ Advantages of SSM:                                               │    │
│     │ • O(n) complexity                                                │    │
│     │ • Implicit long-range dependency via state                      │    │
│     │ • Efficient inference (no KV-cache)                             │    │
│     │                                                                  │    │
│     │ Research: Hybrid Attention + SSM architectures                  │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 🔬 Hướng 3: Multi-Scale Temporal Modeling

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MULTI-SCALE MODELING RESEARCH                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Observation: Time series có patterns ở nhiều scales                        │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  Scale 1 (seconds):  ∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿  (noise, micro-patterns)   │   │
│  │                                                                      │   │
│  │  Scale 2 (minutes):  ╱╲╱╲╱╲╱╲╱╲╱╲╱╲╱╲╱╲  (short-term trends)       │   │
│  │                                                                      │   │
│  │  Scale 3 (hours):    ╱‾‾‾‾╲____╱‾‾‾‾╲___  (daily patterns)         │   │
│  │                                                                      │   │
│  │  Scale 4 (days):     ╱‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾╲___  (weekly patterns)       │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ═══════════════════════════════════════════════════════════════════════   │
│  RESEARCH OPPORTUNITIES:                                                    │
│  ═══════════════════════════════════════════════════════════════════════   │
│                                                                             │
│  1. Hierarchical Transformer                                                │
│                                                                             │
│     Level 3: [══════════════════════════]  Monthly patterns                │
│                        ↑                                                    │
│     Level 2: [═══════] [═══════] [═══════]  Daily patterns                 │
│                  ↑         ↑         ↑                                      │
│     Level 1: [═] [═] [═] [═] [═] [═] [═]   Hourly patterns                 │
│                                                                             │
│     - Bottom-up aggregation + Top-down refinement                          │
│     - Different attention mechanisms per level                             │
│                                                                             │
│  2. Wavelet-Enhanced Transformer                                           │
│     - Decompose signal via wavelets                                        │
│     - Separate transformers for each frequency band                        │
│     - Reconstruct final prediction                                         │
│                                                                             │
│  3. Adaptive Resolution                                                     │
│     - Learn which scales matter for each prediction                        │
│     - Attention-based scale selection                                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 🔬 Hướng 4: Foundation Models cho Time Series

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    FOUNDATION MODEL RESEARCH                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Trend: Xây dựng pretrained models có thể transfer across domains          │
│                                                                             │
│  Current models:                                                            │
│  • Chronos (Amazon): GPT-style, tokenized values                           │
│  • Moirai (Salesforce): Multi-task, any-variate                            │
│  • Time-LLM: Reprogramming existing LLMs                                   │
│  • Lag-LLaMA: LLaMA-based forecasting                                      │
│                                                                             │
│  ═══════════════════════════════════════════════════════════════════════   │
│  OPEN RESEARCH QUESTIONS:                                                   │
│  ═══════════════════════════════════════════════════════════════════════   │
│                                                                             │
│  1. Tokenization for Cross-Domain Transfer                                 │
│     - How to represent values that transfer across domains?                │
│     - Normalization strategies (RevIN, etc.)                               │
│     - Domain-specific vs domain-agnostic tokens                            │
│                                                                             │
│  2. Scaling Laws cho Time Series                                           │
│     - Do LLM scaling laws apply to TS models?                              │
│     - What's the optimal model size vs data size?                          │
│     - Diminishing returns ở mức nào?                                       │
│                                                                             │
│  3. Multimodal Time Series                                                 │
│     - Combine TS với text metadata, images                                 │
│     - Cross-modal attention mechanisms                                     │
│     - Example: Stock + news + social media                                 │
│                                                                             │
│  4. Continual Learning                                                     │
│     - Adapt to distribution shift over time                                │
│     - Online learning với streaming data                                   │
│     - Avoid catastrophic forgetting                                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 🔬 Hướng 5: Physics-Informed & Hybrid Models

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PHYSICS-INFORMED RESEARCH                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Idea: Kết hợp domain knowledge với deep learning                          │
│                                                                             │
│  ═══════════════════════════════════════════════════════════════════════   │
│  RESEARCH OPPORTUNITIES:                                                    │
│  ═══════════════════════════════════════════════════════════════════════   │
│                                                                             │
│  1. Neural ODE + Transformer                                               │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │                                                                  │    │
│     │  dx/dt = f_θ(x, t)    ←── Neural ODE for continuous dynamics    │    │
│     │                                                                  │    │
│     │  Transformer: Capture discrete events, jumps, regime changes    │    │
│     │                                                                  │    │
│     │  Hybrid: ODE backbone + Transformer corrections                 │    │
│     │                                                                  │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│  2. Constraint-Aware Attention                                             │
│     - Inject physical constraints vào attention                            │
│     - Example: Energy conservation, causality                              │
│     - Soft vs hard constraint enforcement                                  │
│                                                                             │
│  3. Decomposition-First Architectures                                      │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │  x(t) = Trend(t) + Seasonal(t) + Residual(t)                    │    │
│     │                                                                  │    │
│     │  • Trend: Linear/polynomial model                               │    │
│     │  • Seasonal: Fourier decomposition                              │    │
│     │  • Residual: Transformer for complex patterns                   │    │
│     │                                                                  │    │
│     │  Each component uses appropriate inductive bias                 │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│  4. Causal Discovery + Forecasting                                         │
│     - Learn causal graph between variables                                 │
│     - Use causal structure to guide attention                              │
│     - Improve interpretability                                             │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 3.3 Practical Research Suggestions

### Cho Người Mới Bắt Đầu

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  SUGGESTED STARTING POINTS                                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  📚 Papers to Read (in order):                                              │
│                                                                             │
│  1. "Are Transformers Effective for TS Forecasting?" (DLinear)             │
│     → Understand the controversy, baseline importance                       │
│                                                                             │
│  2. "PatchTST: A Time Series is Worth 64 Words"                            │
│     → Patch-based tokenization, channel independence                       │
│                                                                             │
│  3. "iTransformer: Inverted Transformers Are Effective"                    │
│     → Novel perspective on how to use attention for TS                     │
│                                                                             │
│  4. "Informer: Beyond Efficient Transformer for LSTF"                      │
│     → ProbSparse attention, generative decoder                             │
│                                                                             │
│  5. "A Survey of Transformer Networks for Time Series Forecasting"         │
│     → Comprehensive overview (2024)                                         │
│                                                                             │
│  🔧 Codebases to Study:                                                     │
│                                                                             │
│  • TSLib: https://github.com/thuml/Time-Series-Library                     │
│  • NeuralForecast: https://github.com/Nixtla/neuralforecast                │
│  • GluonTS: https://github.com/awslabs/gluonts                             │
│                                                                             │
│  📊 Datasets to Practice:                                                   │
│                                                                             │
│  • ETT (Electricity Transformer Temperature)                               │
│  • ECL (Electricity Consuming Load)                                        │
│  • Weather                                                                  │
│  • Traffic                                                                  │
│  • Exchange Rate                                                           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Research Project Ideas

| Difficulty | Project Idea | Expected Contribution |
|------------|--------------|----------------------|
| ⭐ | Benchmark different patching strategies | Empirical analysis |
| ⭐⭐ | Combine Performer + PatchTST | Linear attention for TS |
| ⭐⭐ | Adaptive patch size learning | Architecture innovation |
| ⭐⭐⭐ | Wavelet-enhanced Transformer | Multi-scale modeling |
| ⭐⭐⭐ | Mamba + Transformer hybrid for TS | Architecture innovation |
| ⭐⭐⭐⭐ | Physics-informed attention constraints | Novel methodology |
| ⭐⭐⭐⭐ | Cross-domain TS foundation model | High impact if successful |

---

## 3.4 Tổng Kết

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         KEY TAKEAWAYS                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  1. ĐIỂM NGHẼN SELF-ATTENTION                                              │
│     • O(n²) complexity là bottleneck chính                                 │
│     • Memory > Compute trong thực tế                                       │
│     • Softmax là nguyên nhân khó optimize                                  │
│                                                                             │
│  2. CÁC BIẾN THỂ GIẢI QUYẾT KHÁC NHAU                                      │
│     • Longformer: Sparse patterns (local + global)                         │
│     • Informer: Probabilistic sparsity + distilling                        │
│     • Performer: Kernel approximation (truly linear)                       │
│                                                                             │
│  3. TIME SERIES FORECASTING CÓ ĐẶC THÙ RIÊNG                               │
│     • Tokenization strategy quan trọng                                     │
│     • Intra-variate vs inter-variate dependencies                         │
│     • Multi-scale patterns cần specialized handling                        │
│     • Simple models đôi khi beat complex ones                              │
│                                                                             │
│  4. HƯỚNG NGHIÊN CỨU TIỀM NĂNG                                             │
│     • Adaptive/learned tokenization                                        │
│     • SSM/Mamba integration                                                │
│     • Foundation models                                                    │
│     • Physics-informed approaches                                          │
│     • Multi-scale hierarchical modeling                                    │
│                                                                             │
│  5. PRACTICAL ADVICE                                                        │
│     • Start simple (DLinear baseline)                                      │
│     • Understand your data's characteristics                               │
│     • Match model inductive bias to data structure                         │
│     • Benchmark thoroughly on multiple datasets                            │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## References

1. Vaswani et al. "Attention Is All You Need" (2017)
2. Beltagy et al. "Longformer: The Long-Document Transformer" (2020)
3. Zhou et al. "Informer: Beyond Efficient Transformer for LSTF" (AAAI'21)
4. Choromanski et al. "Rethinking Attention with Performers" (ICLR'21)
5. Zeng et al. "Are Transformers Effective for Time Series Forecasting?" (AAAI'23)
6. Nie et al. "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers" (ICLR'23)
7. Liu et al. "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting" (ICLR'24)
8. Tay et al. "Efficient Transformers: A Survey" (ACM Computing Surveys, 2022)

---
*Tài liệu được biên soạn dựa trên nghiên cứu học thuật và tổng hợp từ các nguồn uy tín.*
