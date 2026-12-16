# Glossary

Every term is added the first time it is used. Turkish explanations are for the user.

| Term | Definition | Türkçe açıklama | Phase |
|---|---|---|---|
| Inference engine | Software that runs a trained model to produce outputs (here: generate text). | Eğitilmiş modeli çalıştırıp metin üreten yazılım. | 0 |
| Prefill | Processing all prompt tokens in one parallel forward pass, producing the first output token and the KV cache. | Prompt'un tüm token'larının tek seferde, paralel işlendiği aşama. | 0 |
| Decode | Generating the answer one token at a time; each step reads all weights once. | Cevabın token token üretildiği aşama. | 0 |
| KV cache | Stored keys and values of all previous tokens, so they are not recomputed at every decode step. | Önceki token'ların K ve V'lerinin saklandığı bellek; her adımda yeniden hesaplanmaz. | 0 |
| Paged KV cache | KV cache split into fixed-size pages from a shared pool; each request has a list of (possibly scattered) pages. | KV cache'in sabit boyutlu sayfalara bölünmesi; otoparktaki park yerleri gibi, istek sırasız sayfalar alabilir. | 0 |
| Kernel | A function that runs on the GPU, executed by many threads in parallel. | GPU'da çalışan tek bir fonksiyon. | 0 |
| Triton | A Python-like language and compiler for writing GPU kernels at the level of blocks instead of single threads. | GPU kernel'larını Python'a benzer bir dille, blok seviyesinde yazmayı sağlayan derleyici. | 0 |
| Program (Triton) | One instance of a Triton kernel that processes one block of data (similar to a CUDA thread block). | Bir veri bloğunu işleyen kernel örneği. | 0 |
| Mask (Triton) | A boolean vector that disables out-of-range loads/stores in the last, partial block. | Son bloktaki dizi sınırı dışındaki okuma/yazmaları kapatan bayrak vektörü. | 0 |
| JIT compilation | Compiling code at first use (just in time) instead of ahead of time; results are cached on disk. | Kodun ilk kullanımda derlenmesi; sonuç diske kaydedilir. | 0 |
| Linker / link step | Combining compiled object files and libraries into one binary; needs library files by exact name (e.g. `libcudart.so`). | Derlenmiş parçaları ve kütüphaneleri tek dosyada birleştirme adımı. | 0 |
| Attention | Each token computes similarity scores (Q·K) with previous tokens, turns them into weights (softmax), and averages their values (V). | Her token'ın önceki token'lara ne kadar "bakacağını" hesaplayıp onların bilgisinin ağırlıklı ortalamasını alması. | 0 |
| GQA (grouped-query attention) | Fewer KV heads than query heads; each KV head is shared by a group of query heads (Qwen3-1.7B: 16 Q, 8 KV). | Birden çok query head'in aynı KV head'ini paylaşması; KV cache'i küçültür. | 0 |
| tie_word_embeddings | The input embedding matrix and the output LM head are the same matrix. | Giriş embedding'i ile çıkış lm_head'in aynı matris olması. | 0 |
| Memory bandwidth | Bytes per second the GPU can move between VRAM and its compute units. | GPU'nun VRAM'den saniyede okuyup yazabildiği bayt miktarı. | 0 |
| L2 cache | A small, fast on-chip memory (32 MB here) in front of VRAM; benchmarks must use data much larger than it. | VRAM'in önündeki küçük, hızlı ara bellek. | 0 |
| Memory-bound | Speed limited by how fast data can be read, not by arithmetic (bs=1 decode). | Hızı hesaplamanın değil bellek okumanın sınırladığı durum. | 0 |
| Compute-bound | Speed limited by arithmetic throughput (FLOP/s), e.g. long prefill or large batches. | Hızı hesaplama gücünün sınırladığı durum. | 0 |
| Roofline | The performance ceiling set by hardware limits; for bs=1 decode: bandwidth / bytes read per token. | Donanımın izin verdiği en yüksek hız sınırı. | 0 |
| TTFT (time to first token) | Time from request to the first generated token (≈ prefill time). | İlk token'ın gelme süresi. | 0 |
| TPOT (time per output token) | Average time per generated token during decode. Decode tok/s = 1000 / TPOT(ms). | Decode sırasında token başına geçen süre. | 0 |
| CUDA event | A GPU-side timestamp recorded in the command stream; used for accurate GPU timing. | GPU'nun kendi zaman damgası; asenkron çalışmada doğru süre ölçümü için. | 0 |
| CPU overhead (launch overhead) | Time the GPU sits idle while Python/CPU prepares and launches the next kernel. | GPU'nun, CPU'nun bir sonraki kernel'ı göndermesini beklerken boş geçirdiği süre. | 0 |
| CUDA Graph | A recorded sequence of GPU kernels replayed with one launch, removing per-kernel CPU overhead. | Kernel dizisini kaydedip tek komutla yeniden oynatma; CPU yükünü kaldırır. | 0 |
| torch.compile | PyTorch's compiler: fuses operations into fewer kernels and can use CUDA Graphs. Recompiles when input shapes change. | PyTorch derleyicisi; işlemleri birleştirir, şekil değişirse yeniden derler. | 0 |
| Static KV cache | A KV cache preallocated at a fixed maximum size, giving fixed tensor shapes (needed for compile/CUDA Graphs). | Baştan sabit boyutta ayrılan KV cache. | 0 |
| safetensors | A simple, safe weight file format: a JSON header (names, shapes, dtypes, offsets) followed by raw tensor bytes; no executable code. | Ağırlık dosya formatı: başta isim/şekil/tip listesi, sonra ham baytlar; içinde çalıştırılabilir kod yok. | 1 |
| mmap (memory mapping) | Mapping a file into the address space so the OS reads pages on demand instead of copying the whole file into RAM. | Dosyayı RAM'e kopyalamadan, gerektikçe sayfa sayfa okunacak şekilde belleğe "bağlamak". | 1 |
| Strict loading | Every checkpoint tensor must match exactly one model parameter (name and shape) and vice versa; any mismatch is an error. | Dosyadaki her tensörün modelde tam bir karşılığı olmalı, tersi de; uyuşmazlık sessizce geçilmez, hata verir. | 1 |
| Embedding | A lookup table that turns each token id into a learned vector (row `id` of a [vocab, hidden] matrix). | Token numarasını öğrenilmiş bir vektöre çeviren tablo; sadece satır seçme. | 1 |
| LM head | The final linear layer that scores every vocabulary token: logits = x @ W.T. | Son vektörden her kelime için puan (logit) üreten katman. | 1 |
| Logits | Raw, unnormalized scores for every vocabulary token; softmax turns them into probabilities. | Her token için ham puan; softmax ile olasılığa dönüşür. | 1 |
| RMSNorm | Divides a vector by its root-mean-square (so its scale is ~1), then multiplies by a learned per-channel weight. | Vektörü "ortalama büyüklüğüne" bölüp ölçeğini 1'e getiren, sonra kanal başına ağırlıkla çarpan normalizasyon. | 1 |
| RoPE (rotary position embedding) | Encodes position by rotating pairs of q/k dimensions by angle position x frequency, so q·k depends only on the distance between tokens. | Konumu, vektör çiftlerini konumla orantılı açıyla döndürerek kodlar; q·k sadece iki token arası mesafeye bağlı olur. | 1 |
| NeoX RoPE layout | RoPE pairing where dimension j rotates with j + head_dim/2 (Qwen3, Llama); the GPT-J layout pairs j with j+1 instead. | Boyut j'nin j+64 ile eşleştiği RoPE düzeni; yanlış düzen sessizce bozuk çıktı verir. | 1 |
| SwiGLU | Gated MLP: down(silu(gate(x)) * up(x)); the gate branch controls how much of each channel passes. | "Kapılı" MLP: bir dal ne kadar geçeceğine karar verir, diğeri neyin geçeceğini taşır. | 1 |
| Bit-identical | Two results equal in every bit (`torch.equal`), not just within a tolerance. | İki sonucun yaklaşık değil, her bitiyle aynı olması. | 1 |
| QK-Norm | An RMSNorm applied to each head's q and k vectors (one shared [head_dim] weight) before RoPE; new in Qwen3, keeps attention scores from growing too large. | Her head'in q ve k vektörüne RoPE'den önce uygulanan RMSNorm; skorların aşırı büyümesini engeller. | 1 |
| Causal mask | Sets attention scores to future tokens to -inf so the softmax gives them zero weight: token i only sees tokens 0..i. | Token'ın geleceği görmesini engelleyen maske; gelecekteki skorlar -inf, ağırlık 0 olur. | 1 |
| Residual stream | The running hidden state that every layer adds its result to (x = x + f(norm(x))). | Her katmanın sonucunu üzerine eklediği ana "veri hattı". | 1 |
| Meta device | A fake PyTorch device holding only shapes/dtypes, no memory; used to build a model before allocating real weights. | Sadece şekil tutan, bellek ayırmayan sahte cihaz; modeli ağırlık ayırmadan kurmak için. | 1 |
| Forward hook | A callback PyTorch runs after a module's forward; used to record every layer's output. | Bir modülün çıktısını kaydetmek için ileri geçişten sonra çağrılan fonksiyon. | 1 |
| TF32 | A GPU shortcut that runs fp32 matmuls with a 10-bit mantissa; must be off for strict fp32 comparisons. | fp32 matmul'larını düşük hassasiyetle yapan kısayol; sıkı fp32 testlerinde kapalı olmalı. | 1 |
| Mutation test (mutant) | A test that plants a known bug and checks that the comparison fails, proving the test can detect it. | Bilerek hata ekleyip testin onu yakaladığını gösteren test; "test gerçekten çalışıyor mu?" kanıtı. | 1 |
| ULP / bf16 step | The gap between two neighbouring representable numbers at a given magnitude; for bf16 it is |x| / 128 rounded down to a power of two. | Bir sayının yanındaki bir sonraki temsil edilebilir sayıya uzaklığı; bf16'da yaklaşık değerin 1/128'i. | 1 |
| Near-tie | A position where the two best logits are within one bf16 step, so rounding alone can change the greedy choice. | En iyi iki token'ın puan farkının bf16 çözünürlüğünden küçük olduğu, yuvarlamanın seçimi değiştirebileceği durum. | 1 |
| Tokenizer | Converts text to token ids and back; Qwen3 uses byte-level BPE from `tokenizer.json`. | Metni token numaralarına ve geri çeviren bileşen. | 1 |
| BPE (byte-pair encoding) | Builds tokens by repeatedly merging the most frequent adjacent byte/piece pairs learned in training; byte-level means any text (any language, emoji) is representable. | Sık görülen bayt çiftlerini birleştirerek token oluşturan yöntem; bayt seviyesinde olduğu için her metin temsil edilebilir. | 1 |
| Special / added token | A string (e.g. `<|im_start|>`, `<think>`) matched as a whole before BPE, so it is always exactly one id. | Bölünmeden tek token olarak tanınan özel dizgi. | 1 |
| Chat template | A Jinja program shipped with the model that turns a message list into the exact prompt text format used in training. | Mesaj listesini modelin eğitimde gördüğü metin biçimine çeviren, modelle gelen Jinja şablonu. | 1 |
| Jinja | A text template language (`{{ }}` outputs, `{% %}` logic); rendered in a sandbox because templates come from the internet. | `{{ }}` ve `{% %}` kullanan şablon dili; güvenlik için sandbox içinde çalıştırılır. | 1 |
| BOS / EOS | Beginning / end of sequence tokens. Qwen3 adds no BOS; generation stops on any EOS id (151645 `<|im_end|>`, 151643 `<|endoftext|>`). | Dizi başı / sonu token'ları; Qwen3'te BOS yok, iki EOS var. | 1 |
| NFC normalization | Unicode normal form that merges base letter + combining mark into one character (s + ̧ -> ş). | Harf + birleşik işareti tek karaktere birleştiren Unicode biçimi. | 1 |
| Thinking mode | Qwen3 option: the model first writes reasoning inside `<think>...</think>`; `enable_thinking=False` pre-fills an empty think block. | Modelin cevaptan önce `<think>` içinde düşünmesi; kapatılınca boş think bloğu eklenir. | 1 |
| Greedy decoding | Always pick the highest-scoring token (argmax); deterministic, used as the correctness reference. | Her adımda en yüksek puanlı token'ı seçmek; rastgelelik yok, doğruluk testi için ideal. | 1 |
| Cache-less generation | Re-running the whole sequence every step; per-step cost grows with context (attention quadratically), unlike KV-cached decode. | Her adımda tüm diziyi baştan hesaplamak; bağlam uzadıkça adım maliyeti hızla büyür. | 1 |
| Contiguous KV cache | One preallocated [layers, max_len, kv_heads, head_dim] tensor per sequence; simple and fixed-shape, but wastes memory with many requests (paged cache fixes that). | Her dizi için tek parça, önceden ayrılmış cache; basit ama çok istekte israf eder. | 2 |
| NHD layout | KV memory order [tokens (N), heads (H), head_dim (D)]; FlashInfer's default for contiguous and paged caches. | Bellekte sıra: token, head, boyut. | 2 |
| Caching allocator | PyTorch's GPU memory pool: freed tensors return to the pool and are reused, so most allocations do not call cudaMalloc, but each op still makes an allocator call. | PyTorch'un GPU bellek havuzu; çoğu ayırma cudaMalloc çağırmaz ama her işlem yine havuzdan yer ister. | 2 |
| Host-to-device copy (H2D) | Copying data from CPU memory to GPU memory; inside a decode step it also forces CPU/GPU coordination and blocks CUDA graph capture. | CPU belleğinden GPU'ya kopya; decode adımında olmamalı. | 2 |
| GEMV | General matrix-vector multiply: at batch size 1 every linear layer is one; it reads the whole weight matrix for very little math, so it is memory-bound. | Matris-vektör çarpımı; bs=1'de tüm linear katmanlar böyle, bellek okuma hızı belirler. | 2 |
| Weight fusion (QKV / gate_up) | Concatenating weight matrices that read the same input into one, so one larger GEMM replaces several small ones (fewer launches, better bandwidth). | Aynı girdiyi okuyan matrisleri tek matriste birleştirmek. | 2 |
| A/B measurement | Alternating runs with a feature on and off in the same session, so thermal and clock drift affect both sides equally. | Bir özelliği açık/kapalı sırayla ölçmek; sıcaklık kaynaklı oynamayı iki tarafa eşit dağıtır. | 2 |
| Online softmax | Computing softmax over K/V tiles one at a time while keeping a running max and sum, so the full score matrix is never written to VRAM (the core idea of FlashAttention/FlashInfer). | Skor tablosunu VRAM'e yazmadan, parça parça ilerlerken softmax'ı güncellemek. | 2 |
| Attention backend | The implementation that computes attention (here: our torch code or FlashInfer kernels); same math, different speed and rounding. | Attention'ı hesaplayan uygulama; aynı matematik, farklı hız ve yuvarlama. | 2 |
| Kernel fusion | Doing several consecutive elementwise/reduction ops in one kernel, so intermediates stay in registers instead of round-tripping through VRAM, and one launch replaces many. | Ardışık küçük işlemleri tek kernel'da yapmak; ara sonuçlar belleğe yazılmaz, tek başlatma yeter. | 2 |
| Fused add + RMSNorm | One kernel that adds a branch output to the residual stream and normalizes the sum, writing both (vLLM/SGLang/FlashInfer have one; ours is in Triton). | Residual toplamayı ve RMSNorm'u tek kernel'da yapmak. | 2 |
| Double rounding | Rounding a value twice (e.g. normalize -> bf16, times weight -> bf16); a 1-step difference after the first rounding can become 2 steps after the second. | Bir değerin iki kez yuvarlanması; ilk yuvarlamadaki 1 adımlık fark ikincide 2 adıma çıkabilir. | 2 |
