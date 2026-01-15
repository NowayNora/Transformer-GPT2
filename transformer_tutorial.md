# 🔮 HIỂU SÂU KIẾN TRÚC TRANSFORMER
## Tài Liệu Học Tập Dựa Trên Transformer Explainer (Georgia Tech)

---

# 1. TÓM TẮT TỔNG QUAN

## 1.1 Transformer Giải Quyết Vấn Đề Gì?

Transformer được giới thiệu trong bài báo nổi tiếng **"Attention is All You Need"** (2017) để giải quyết các vấn đề cốt lõi trong xử lý chuỗi dữ liệu tuần tự:

| Vấn đề | Mô tả | Giải pháp của Transformer |
|--------|-------|---------------------------|
| **Long-range dependencies** | Khó nắm bắt mối quan hệ giữa các từ ở xa nhau trong câu | Self-Attention cho phép mọi token "nhìn thấy" mọi token khác |
| **Sequential bottleneck** | RNN/LSTM xử lý tuần tự → chậm, không song song hóa được | Xử lý toàn bộ chuỗi cùng lúc (parallel processing) |
| **Vanishing gradients** | Gradient "biến mất" qua nhiều bước thời gian | Residual connections + attention trực tiếp |

**Nguyên lý cốt lõi**: Transformer hoạt động dựa trên **next-token prediction** - dự đoán token tiếp theo có khả năng xuất hiện cao nhất dựa trên input đã cho.

## 1.2 Vì Sao Transformer Thay Thế RNN/LSTM?

```
┌─────────────────────────────────────────────────────────────────┐
│                    SO SÁNH KIẾN TRÚC                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  RNN/LSTM:  [x₁] → [h₁] → [x₂] → [h₂] → [x₃] → [h₃] → ...     │
│             ↑                                                   │
│             Xử lý TUẦN TỰ - phải đợi bước trước hoàn thành     │
│                                                                 │
│  Transformer:                                                   │
│             [x₁]  [x₂]  [x₃]  [x₄]  [x₅]                       │
│               ↓    ↓    ↓    ↓    ↓                            │
│             ╔═══════════════════════════╗                       │
│             ║   SELF-ATTENTION          ║  ← Xử lý SONG SONG   │
│             ║   (mọi token kết nối)     ║                       │
│             ╚═══════════════════════════╝                       │
│               ↓    ↓    ↓    ↓    ↓                            │
│             [y₁]  [y₂]  [y₃]  [y₄]  [y₅]                       │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Ưu điểm vượt trội:**
- **Parallelization**: Huấn luyện nhanh hơn nhiều lần trên GPU
- **Global context**: Mọi token có thể trực tiếp attend đến bất kỳ token nào khác
- **Scalability**: Dễ dàng scale lên mô hình lớn (GPT, LLaMA, Gemini)

## 1.3 Ý Nghĩa Kiến Trúc Encoder-Decoder

Transformer gốc có cấu trúc **Encoder-Decoder** cho bài toán sequence-to-sequence (như dịch máy):

```
┌──────────────────┐     ┌──────────────────┐
│     ENCODER      │     │     DECODER      │
│                  │     │                  │
│  Input: "Xin    │────→│  Output: "Hello" │
│   chào"          │     │                  │
│                  │     │                  │
│  • Hiểu context  │     │  • Sinh output   │
│  • Tạo biểu diễn │     │  • Token by token│
└──────────────────┘     └──────────────────┘
```

**Tuy nhiên**, các LLM hiện đại như GPT sử dụng kiến trúc **Decoder-only**:
- Chỉ cần Decoder với **masked self-attention**
- Phù hợp cho text generation (sinh văn bản từ prompt)
- GPT-2 (được dùng trong Transformer Explainer) là ví dụ điển hình

---

# 2. PHÂN TÍCH THEO TỪNG KHỐI

## 2.1 Tokenization & Embedding

### Mục Đích
Chuyển đổi văn bản (text) thành vector số học mà neural network có thể xử lý.

### Cách Hoạt Động

**Bước 1: Tokenization**
```
Input: "Data visualization empowers users to"
       ↓ Tokenize
Tokens: ["Data", "visual", "ization", "emp", "owers", "users", "to"]
Token IDs: [1234, 5678, 9012, 3456, 7890, 2468, 1357]
```

> **Trực quan từ website**: Khi nhập prompt, bạn thấy text được chia thành các ô màu riêng biệt. Mỗi ô là một token - có thể là từ hoàn chỉnh hoặc subword (như "empowers" → "emp" + "owers").

**Bước 2: Token Embedding**
- Mỗi token ID được map sang một vector 768 chiều (trong GPT-2 small)
- Ma trận embedding có kích thước: `(50,257 tokens × 768 dimensions)` ≈ **39 triệu parameters**

### Trực Giác Toán Học
```
Embedding Matrix E ∈ ℝ^(V×d)
    V = vocabulary size (50,257)
    d = embedding dimension (768)

token_id = 1234
embedding_vector = E[1234] ∈ ℝ^768
```

Các từ có nghĩa tương tự sẽ có vector gần nhau trong không gian 768 chiều này (ví dụ: "cat" và "kitten" gần nhau hơn "cat" và "democracy").

---

## 2.2 Positional Encoding

### Mục Đích
Self-Attention bản chất là **permutation-invariant** (không quan tâm thứ tự). Positional Encoding thêm thông tin về vị trí của mỗi token.

### Cách Hoạt Động

**GPT-2** học positional encoding từ dữ liệu (learned positional embeddings):
```
Position Matrix P ∈ ℝ^(max_seq_length × d)
    max_seq_length = 1024 (GPT-2)
    d = 768
```

**Transformer gốc** dùng công thức sinusoidal:
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```

### Trực Quan Từ Website
Trong Transformer Explainer, bạn thấy một ma trận positional encoding riêng biệt. Mỗi hàng tương ứng với một vị trí trong chuỗi input.

### Final Embedding
```
Final_Embedding = Token_Embedding + Positional_Encoding
```

> **Trực giác**: Giống như đánh số trang sách - nội dung quan trọng, nhưng vị trí cũng quan trọng!

---

## 2.3 Self-Attention (Query, Key, Value)

### Mục Đích
Cho phép mỗi token "tham khảo" thông tin từ tất cả các token khác trong chuỗi để xây dựng biểu diễn phong phú hơn.

### Cách Hoạt Động - Phép Ẩn Dụ Tìm Kiếm Web

| Thành phần | Ẩn dụ Web Search | Ý nghĩa |
|------------|------------------|---------|
| **Query (Q)** | Từ khóa tìm kiếm bạn gõ | "Tôi đang tìm thông tin gì?" |
| **Key (K)** | Tiêu đề các trang web kết quả | "Trang này chứa nội dung gì?" |
| **Value (V)** | Nội dung thực tế của trang web | "Đây là thông tin bạn cần" |

### Công Thức Tính Q, K, V

```
Q = Embedding × W_Q + b_Q
K = Embedding × W_K + b_K  
V = Embedding × W_V + b_V

Trong đó:
    Embedding ∈ ℝ^(seq_len × d)
    W_Q, W_K, W_V ∈ ℝ^(d × d)
```

### Trực Quan Từ Website
Khi expand phần "Attention", bạn thấy 3 ma trận Q, K, V được tính từ embedding. Mỗi token có vector Q, K, V riêng.

```
┌─────────────┐
│  Embedding  │
│  (768-dim)  │
└──────┬──────┘
       │
       ├──────→ × W_Q ──→ [Query Vector]
       │
       ├──────→ × W_K ──→ [Key Vector]
       │
       └──────→ × W_V ──→ [Value Vector]
```

---

## 2.4 Scaled Dot-Product Attention

### Mục Đích
Tính "điểm attention" giữa các cặp token để biết token nào nên "chú ý" đến token nào.

### Công Thức Chính

```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

### Phân Tích Từng Bước

**Bước 1: Dot Product (Q × K^T)**
```
Attention_Scores = Q × K^T

Kết quả: Ma trận (seq_len × seq_len)
Ý nghĩa: Score[i][j] = mức độ token i "quan tâm" đến token j
```

**Bước 2: Scaling (÷ √d_k)**
```
Scaled_Scores = Attention_Scores / √d_k

Tại sao? Khi d_k lớn, dot product có thể rất lớn → softmax bị saturate
√d_k = √64 = 8 (với head_dim = 64)
```

**Bước 3: Masking (cho Decoder)**
```
┌─────────────────────────────┐
│  "Data"  "visual" "ization" │
│ ┌─────┬─────┬─────┐         │
│ │  ✓  │  ✗  │  ✗  │ "Data"  │  ✗ = -∞ (masked)
│ ├─────┼─────┼─────┤         │
│ │  ✓  │  ✓  │  ✗  │ "visual"│  Token chỉ được nhìn
│ ├─────┼─────┼─────┤         │  các token bên TRÁI
│ │  ✓  │  ✓  │  ✓  │ "ization"│
│ └─────┴─────┴─────┘         │
└─────────────────────────────┘
```

**Bước 4: Softmax**
```
Attention_Weights = softmax(Masked_Scores)

Mỗi hàng sum = 1.0 (phân phối xác suất)
```

**Bước 5: Nhân với Value**
```
Output = Attention_Weights × V

Mỗi token output = weighted sum của các Value vectors
```

### Trực Quan Từ Website
- Hover vào một token → thấy attention weights phân bổ sang các token khác
- Ma trận attention được visualize với màu sắc (đậm = attention cao)
- Phần trên đường chéo bị mask (màu xám/đen)

---

## 2.5 Multi-Head Attention

### Mục Đích
Một attention head có thể chỉ capture một loại relationship. Multi-head cho phép model học nhiều loại patterns khác nhau **song song**.

### Cách Hoạt Động

GPT-2 small có **12 attention heads**:

```
                    Embedding (768-dim)
                          │
        ┌─────────────────┼─────────────────┐
        ↓                 ↓                 ↓
    ┌───────┐         ┌───────┐         ┌───────┐
    │Head 1 │         │Head 2 │   ...   │Head 12│
    │(64-d) │         │(64-d) │         │(64-d) │
    └───┬───┘         └───┬───┘         └───┬───┘
        │                 │                 │
        └─────────────────┼─────────────────┘
                          ↓
                    Concatenate (768-dim)
                          ↓
                    Linear Projection
                          ↓
                    Output (768-dim)
```

### Công Thức

```
head_i = Attention(Q_i, K_i, V_i)

    Q_i = Embedding × W_Q^i    (768 → 64)
    K_i = Embedding × W_K^i    (768 → 64)
    V_i = Embedding × W_V^i    (768 → 64)

MultiHead = Concat(head_1, ..., head_12) × W_O

    Concat shape: (seq_len, 768)
    W_O shape: (768, 768)
```

### Trực Giác
- **Head 1**: có thể học "subject-verb agreement"
- **Head 2**: có thể học "adjective-noun proximity"
- **Head 3**: có thể learn "semantic similarity"
- ...

### Trực Quan Từ Website
Khi expand Multi-Head Attention, bạn thấy 12 attention matrices song song. Mỗi head có pattern riêng biệt.

---

## 2.6 Feed Forward Network (MLP)

### Mục Đích
Sau khi attention thu thập thông tin từ các token khác, MLP **xử lý độc lập từng token** để:
- Tạo representations phi tuyến phức tạp hơn
- Expand rồi compress dimension để học patterns phong phú

### Cách Hoạt Động

```
┌─────────────────────────────────────────────────┐
│                MLP Architecture                  │
│                                                  │
│    Input (768-dim)                              │
│         ↓                                        │
│    Linear₁: 768 → 3072 (expand 4×)              │
│         ↓                                        │
│    GELU Activation                              │
│         ↓                                        │
│    Linear₂: 3072 → 768 (compress back)          │
│         ↓                                        │
│    Output (768-dim)                             │
│                                                  │
└─────────────────────────────────────────────────┘
```

### Công Thức

```
MLP(x) = Linear₂(GELU(Linear₁(x)))

    Linear₁: h = xW₁ + b₁    (768 → 3072)
    GELU(h) ≈ 0.5h(1 + tanh(√(2/π)(h + 0.044715h³)))
    Linear₂: out = h'W₂ + b₂  (3072 → 768)
```

### Trực Giác
- **Expansion (768 → 3072)**: Chiếu lên không gian cao chiều hơn để "nhìn thấy" các patterns ẩn
- **GELU**: Non-linearity mềm, smooth hơn ReLU
- **Compression (3072 → 768)**: Giữ lại thông tin quan trọng, bỏ noise

### Trực Quan Từ Website
Trong visualization, MLP được show như một khối expand-compress. Các giá trị intermediate (3072-dim) được hiển thị với color coding.

---

## 2.7 Residual Connection

### Mục Đích
Giải quyết **vanishing gradient problem** khi stack nhiều layer, cho phép gradient "chảy thẳng" qua network.

### Cách Hoạt Động

```
┌──────────────────────────────────────┐
│                                      │
│   x ─────────────┬─────────────→ (+) │
│                  │                ↑  │
│                  ↓                │  │
│            ┌──────────┐           │  │
│            │SubLayer  │───────────┘  │
│            │(Attention│              │
│            │ or MLP)  │              │
│            └──────────┘              │
│                                      │
│   Output = x + SubLayer(x)           │
│                                      │
└──────────────────────────────────────┘
```

### Công Thức
```
output = x + SubLayer(LayerNorm(x))

Hoặc (Post-LN variant):
output = LayerNorm(x + SubLayer(x))
```

### Trực Giác
- Nếu SubLayer "không học được gì", output = input (identity mapping)
- Gradient có đường đi trực tiếp từ loss về input
- Cho phép train mạng rất sâu (GPT-2: 12 blocks, GPT-3: 96 blocks)

### Trực Quan Từ Website
Đường mũi tên "bypass" xung quanh mỗi attention block và MLP block thể hiện residual connections.

---

## 2.8 Layer Normalization

### Mục Đích
Ổn định quá trình training bằng cách normalize activations, giúp model converge nhanh hơn.

### Cách Hoạt Động

```
LayerNorm(x) = γ × (x - μ) / √(σ² + ε) + β

Trong đó:
    μ = mean(x)      across feature dimension
    σ² = var(x)      across feature dimension
    γ, β             learnable parameters (scale & shift)
    ε = 1e-5         numerical stability
```

### So Sánh với Batch Normalization

| | Layer Norm | Batch Norm |
|---|---|---|
| Normalize across | Features (768 dims) | Batch samples |
| Dependency | Token độc lập | Cần batch |
| Sequence length | Không ảnh hưởng | Problematic |

### Vị Trí Trong Transformer Block

GPT-2 sử dụng **Pre-LN** (normalize trước sublayer):
```
x → LayerNorm → Attention → + → LayerNorm → MLP → +
    ↑                      ↑                      ↑
    └──────────────────────┘──────────────────────┘
         Residual connections
```

### Trực Quan Từ Website
Layer Norm được hiển thị như các khối nhỏ trước Attention và MLP. Hover để xem mean/variance values.

---

## 2.9 Output Projection & Softmax

### Mục Đích
Chuyển đổi final hidden states thành probability distribution trên vocabulary để predict next token.

### Cách Hoạt Động

```
┌─────────────────────────────────────────────────┐
│                                                  │
│  Final Hidden State (768-dim)                   │
│              ↓                                   │
│  Linear Projection: 768 → 50,257 (vocab size)   │
│              ↓                                   │
│         Logits (50,257-dim)                     │
│              ↓                                   │
│  Temperature Scaling: logits / T                │
│              ↓                                   │
│         Softmax                                  │
│              ↓                                   │
│  Probabilities (sum = 1.0)                      │
│              ↓                                   │
│         Sampling (top-k, top-p)                 │
│              ↓                                   │
│       Next Token                                │
│                                                  │
└─────────────────────────────────────────────────┘
```

### Công Thức

```
logits = h_final × W_vocab + b_vocab    # (768 → 50,257)

# Temperature scaling
scaled_logits = logits / temperature

# Softmax
P(token_i) = exp(scaled_logits_i) / Σⱼ exp(scaled_logits_j)
```

### Temperature Effects

| Temperature | Effect | Use case |
|-------------|--------|----------|
| T < 1 | Sharper distribution, more confident | Factual, consistent output |
| T = 1 | Unchanged | Default |
| T > 1 | Flatter distribution, more random | Creative writing |

### Sampling Strategies

**Top-k Sampling**:
```
Chỉ giữ lại k tokens có probability cao nhất
Ví dụ: k=5 → chỉ sample từ 5 candidates hàng đầu
```

**Top-p (Nucleus) Sampling**:
```
Giữ lại smallest set of tokens có cumulative probability ≥ p
Ví dụ: p=0.9 → sample từ tokens chiếm 90% probability mass
```

### Trực Quan Từ Website
- Slider temperature cho phép thay đổi real-time
- Bar chart hiển thị top tokens và probabilities
- Toggle giữa top-k và top-p để thấy sự khác biệt

---

# 3. DIỄN GIẢI ATTENTION BẰNG VÍ DỤ CỤ THỂ

## Ví Dụ: "The cat sat on the mat because it was tired"

### Attention Visualization

```
                "The" "cat" "sat" "on" "the" "mat" "because" "it" "was" "tired"
              ┌─────────────────────────────────────────────────────────────────┐
    "The"     │ 1.0   -     -     -     -     -      -       -     -      -    │
    "cat"     │ 0.3  0.7    -     -     -     -      -       -     -      -    │
    "sat"     │ 0.1  0.4   0.5    -     -     -      -       -     -      -    │
    "on"      │ 0.1  0.1   0.2   0.6    -     -      -       -     -      -    │
    "the"     │ 0.1  0.1   0.1   0.3   0.4    -      -       -     -      -    │
    "mat"     │ 0.1  0.1   0.1   0.2   0.2   0.3     -       -     -      -    │
    "because" │ 0.05 0.1   0.3   0.05  0.05  0.1   0.35      -     -      -    │
    "it"      │ 0.1  0.5   0.1   0.05  0.05  0.1   0.05    0.05    -      -    │  ← "it" attend mạnh đến "cat"
    "was"     │ 0.1  0.2   0.1   0.1   0.1   0.1   0.1     0.15  0.05     -    │
    "tired"   │ 0.05 0.3   0.1   0.05  0.05  0.2   0.05    0.1   0.1    0.0   │
              └─────────────────────────────────────────────────────────────────┘
```

### Giải Thích Chi Tiết

**Token "it" (hàng 8) attend mạnh đến "cat" (0.5)**

Tại sao?
1. **Coreference resolution**: "it" là đại từ thay thế cho "cat"
2. **Semantic matching**: 
   - Query của "it" tìm kiếm: "đại từ cần antecedent"
   - Key của "cat" đáp ứng: "danh từ, animate, singular"
3. **Attention mechanism học được**:
   - Nhiều training examples có pattern "noun ... pronoun" 
   - Model học rằng pronouns thường refer back to nearby nouns

**Token "tired" attend đến "cat" (0.3) và "mat" (0.2)**

Lý do:
- "tired" cần context để hiểu "ai/cái gì tired?"
- "cat" là candidate (subject of clause)
- "mat" cũng được check (nhưng không hợp semantic)

### Masked Attention Illustration

```
Đang generate token thứ 8 ("it"):

Visible context: "The cat sat on the mat because"
                  ↑   ↑   ↑   ↑   ↑   ↑     ↑
                  Attention có thể "nhìn" các token này

Future tokens: [it] [was] [tired]
               ↑     ↑      ↑
               MASKED - không được peek!
```

---

# 4. LIÊN HỆ VỚI THỰC TẾ

## 4.1 Transformer Trong LLM Hiện Đại

```
┌─────────────────────────────────────────────────────────────────┐
│                    LLM ARCHITECTURE EVOLUTION                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  GPT-2 (2019)     GPT-3 (2020)      GPT-4 (2023)               │
│  ├─ 12 blocks     ├─ 96 blocks      ├─ (unknown)               │
│  ├─ 124M params   ├─ 175B params    ├─ ~1.7T params (rumored)  │
│  ├─ 768 dims      ├─ 12,288 dims    ├─ MoE architecture        │
│  └─ Decoder-only  └─ Decoder-only   └─ Decoder-only            │
│                                                                  │
│  LLaMA (Meta)     Gemini (Google)   Claude (Anthropic)         │
│  ├─ 7B-70B        ├─ Multimodal     ├─ Constitutional AI       │
│  ├─ Open weights  ├─ Cross-modal    ├─ Focus on safety         │
│  └─ RoPE pos enc  │  attention      └─ Transformer-based       │
│                   └─ Transformer                                 │
│                      core                                        │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Các Biến Thể Transformer Trong Production

| Model | Architecture | Key Innovation |
|-------|--------------|----------------|
| **BERT** | Encoder-only | Bidirectional attention, MLM pretraining |
| **GPT family** | Decoder-only | Autoregressive generation, scale |
| **T5** | Encoder-Decoder | Text-to-text unified framework |
| **Vision Transformer (ViT)** | Encoder | Image patches as tokens |
| **Whisper** | Encoder-Decoder | Audio → text transcription |

## 4.2 Vì Sao Attention Phù Hợp Với LLM?

### Lý do 1: Parallelization → Scale lên dễ dàng

```
Training Efficiency:

RNN/LSTM: O(n) sequential steps → limited by longest sequence
Transformer: O(1) "depth" (all positions computed parallel)

GPT-3 trained on thousands of GPUs in weeks
Equivalent RNN training: months/years
```

### Lý do 2: In-Context Learning

```
Prompt: "Translate English to French:
         sea otter → loutre de mer
         cheese → fromage
         hello →"

Model Output: "bonjour"

Attention mechanism:
- Pattern-match trong context
- Không cần fine-tuning
- "Few-shot learning" trong inference
```

### Lý do 3: Long-Range Dependencies

```
"The trophy doesn't fit in the brown suitcase because it's too big."
                                                    ↑
                                            What does "it" refer to?

RNN struggles: Information decay over distance
Transformer: Direct attention path, single hop
```

## 4.3 Ưu và Nhược Điểm của Transformer

### ✅ Ưu Điểm

| Aspect | Benefit |
|--------|---------|
| **Parallelization** | Training nhanh trên GPU clusters |
| **Global context** | Mọi token có thể attend to any other token |
| **Scalability** | Proven to scale to trillions of parameters |
| **Transfer learning** | Pretrain once, fine-tune for many tasks |
| **Flexibility** | Text, image, audio, multimodal |

### ❌ Nhược Điểm

| Aspect | Challenge |
|--------|-----------|
| **Quadratic complexity** | Attention: O(n²) với sequence length n |
| **Memory hungry** | KV-cache grows with context length |
| **Position limitation** | Fixed max context (though being addressed) |
| **Computational cost** | Inference expensive for large models |
| **Interpretability** | Attention patterns không always meaningful |

### Các Giải Pháp Đang Phát Triển

```
Quadratic Complexity → Linear Attention variants
                       (Linformer, Performer, Flash Attention)

Context Length      → Sliding Window (Longformer)
                       Rotary Position Embedding (RoPE)
                       Ring Attention

Memory              → Quantization (INT8, INT4)
                       KV-cache compression
                       PagedAttention (vLLM)
```

---

# 5. TỔNG KẾT DẠNG SƠ ĐỒ TƯ DUY

## 5.1 Pipeline Tổng Quan

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                         TRANSFORMER PIPELINE (GPT-2)                          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  INPUT TEXT: "Data visualization empowers users to"                          ║
║       │                                                                       ║
║       ▼                                                                       ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  STEP 1: TOKENIZATION                                                    │ ║
║  │  "Data" → 6060 | "visual" → 5765 | "ization" → 1634 | ...              │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║       │                                                                       ║
║       ▼                                                                       ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  STEP 2: EMBEDDING                                                       │ ║
║  │  Token ID → 768-dim vector (lookup from 50,257 × 768 matrix)            │ ║
║  │  + Positional Encoding (learned, 768-dim per position)                  │ ║
║  │  = Final Embedding (768-dim per token)                                  │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║       │                                                                       ║
║       ▼                                                                       ║
║  ╔═════════════════════════════════════════════════════════════════════════╗ ║
║  ║  TRANSFORMER BLOCK (×12 blocks)                                         ║ ║
║  ╠═════════════════════════════════════════════════════════════════════════╣ ║
║  ║                                                                          ║ ║
║  ║  ┌─────────────────────────────────────────────────────────────────────┐║ ║
║  ║  │  Layer Norm 1                                                       │║ ║
║  ║  └─────────────────────────────────────────────────────────────────────┘║ ║
║  ║       │                                                                  ║ ║
║  ║       ▼                                                                  ║ ║
║  ║  ┌─────────────────────────────────────────────────────────────────────┐║ ║
║  ║  │  MULTI-HEAD SELF-ATTENTION (12 heads)                               │║ ║
║  ║  │  ┌───────────────────────────────────────────────────────────────┐  │║ ║
║  ║  │  │ 1. Compute Q, K, V matrices (768 → 768 each)                  │  │║ ║
║  ║  │  │ 2. Split into 12 heads (768 → 12 × 64)                        │  │║ ║
║  ║  │  │ 3. Scaled Dot-Product Attention per head                      │  │║ ║
║  ║  │  │    • Attention = softmax(QKᵀ/√64 + mask) × V                  │  │║ ║
║  ║  │  │ 4. Concatenate heads (12 × 64 → 768)                          │  │║ ║
║  ║  │  │ 5. Output projection (768 → 768)                              │  │║ ║
║  ║  │  └───────────────────────────────────────────────────────────────┘  │║ ║
║  ║  └─────────────────────────────────────────────────────────────────────┘║ ║
║  ║       │                                                                  ║ ║
║  ║       ▼                                                                  ║ ║
║  ║  ┌───────────────┐                                                       ║ ║
║  ║  │ + Residual    │ ←── (add original input)                             ║ ║
║  ║  └───────────────┘                                                       ║ ║
║  ║       │                                                                  ║ ║
║  ║       ▼                                                                  ║ ║
║  ║  ┌─────────────────────────────────────────────────────────────────────┐║ ║
║  ║  │  Layer Norm 2                                                       │║ ║
║  ║  └─────────────────────────────────────────────────────────────────────┘║ ║
║  ║       │                                                                  ║ ║
║  ║       ▼                                                                  ║ ║
║  ║  ┌─────────────────────────────────────────────────────────────────────┐║ ║
║  ║  │  FEED FORWARD NETWORK (MLP)                                         │║ ║
║  ║  │  ┌───────────────────────────────────────────────────────────────┐  │║ ║
║  ║  │  │ Linear₁: 768 → 3072 (expand 4×)                               │  │║ ║
║  ║  │  │ GELU activation                                                │  │║ ║
║  ║  │  │ Linear₂: 3072 → 768 (compress back)                           │  │║ ║
║  ║  │  └───────────────────────────────────────────────────────────────┘  │║ ║
║  ║  └─────────────────────────────────────────────────────────────────────┘║ ║
║  ║       │                                                                  ║ ║
║  ║       ▼                                                                  ║ ║
║  ║  ┌───────────────┐                                                       ║ ║
║  ║  │ + Residual    │ ←── (add input to this sub-block)                    ║ ║
║  ║  └───────────────┘                                                       ║ ║
║  ║                                                                          ║ ║
║  ╚══════════════════════════════════════════════════════════════════════════╝ ║
║       │                                                                       ║
║       ▼  (repeat 12 times)                                                   ║
║                                                                               ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  FINAL LAYER NORM                                                        │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║       │                                                                       ║
║       ▼                                                                       ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  OUTPUT PROJECTION                                                       │ ║
║  │  Linear: 768 → 50,257 (vocabulary size)                                 │ ║
║  │  → Logits for each token in vocabulary                                  │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║       │                                                                       ║
║       ▼                                                                       ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  TEMPERATURE SCALING & SOFTMAX                                          │ ║
║  │  scaled_logits = logits / temperature                                   │ ║
║  │  probabilities = softmax(scaled_logits)                                 │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║       │                                                                       ║
║       ▼                                                                       ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  SAMPLING (Top-k or Top-p)                                              │ ║
║  │  Select next token from probability distribution                        │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║       │                                                                       ║
║       ▼                                                                       ║
║  OUTPUT: "explore" (or other high-probability token)                         ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

## 5.2 Cheat Sheet - Tham Số GPT-2 Small

```
┌──────────────────────────────────────────────────────────────┐
│                    GPT-2 SMALL SPECIFICATIONS                 │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│  Total Parameters:        124 Million                        │
│                                                               │
│  Vocabulary Size:         50,257 tokens                      │
│  Max Context Length:      1,024 tokens                       │
│  Embedding Dimension:     768                                │
│                                                               │
│  Number of Blocks:        12                                 │
│  Attention Heads:         12 per block                       │
│  Head Dimension:          64 (768 ÷ 12)                      │
│                                                               │
│  MLP Hidden Size:         3,072 (768 × 4)                    │
│  Activation Function:     GELU                               │
│                                                               │
│  Normalization:           Pre-Layer Norm                     │
│  Position Encoding:       Learned                            │
│                                                               │
└──────────────────────────────────────────────────────────────┘
```

## 5.3 Công Thức Quan Trọng Tổng Hợp

```
┌──────────────────────────────────────────────────────────────┐
│                      KEY EQUATIONS                            │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│  1. Self-Attention:                                          │
│     Attention(Q,K,V) = softmax(QKᵀ/√dₖ) × V                  │
│                                                               │
│  2. Multi-Head:                                              │
│     MultiHead = Concat(head₁,...,headₕ) × Wᴼ                 │
│     where headᵢ = Attention(QWᵢᵠ, KWᵢᴷ, VWᵢⱽ)                │
│                                                               │
│  3. Feed Forward:                                            │
│     FFN(x) = GELU(xW₁ + b₁)W₂ + b₂                          │
│                                                               │
│  4. Layer Norm:                                              │
│     LN(x) = γ × (x - μ)/√(σ² + ε) + β                       │
│                                                               │
│  5. Transformer Block:                                       │
│     h = x + Attention(LN(x))                                 │
│     output = h + FFN(LN(h))                                  │
│                                                               │
│  6. Output Probability:                                      │
│     P(next_token) = softmax(hW_vocab / temperature)          │
│                                                               │
└──────────────────────────────────────────────────────────────┘
```

---

## 📚 Tài Liệu Tham Khảo

1. **Transformer Explainer** - Georgia Tech Polo Club
   https://poloclub.github.io/transformer-explainer/

2. **"Attention is All You Need"** - Vaswani et al., 2017
   https://arxiv.org/abs/1706.03762

3. **The Illustrated Transformer** - Jay Alammar
   https://jalammar.github.io/illustrated-transformer/

4. **nanoGPT** - Andrej Karpathy
   https://github.com/karpathy/nanoGPT

---

*Tài liệu được tổng hợp dựa trên Transformer Explainer visualization tool, kết hợp với kiến thức Deep Learning/NLP cơ bản.*
