# Tiny Recursive Models (TRM) - Model Architecture Documentation

## Overview

The Tiny Recursive Models (TRM) architecture is a recursive reasoning approach that achieves 45% on ARC-AGI-1 and 8% on ARC-AGI-2 using only 7M parameters. This document provides a detailed technical overview of the model architecture with references to the codebase.

**Key Principle**: Recursive reasoning through iterative refinement of latent states, without hierarchical levels or biological constraints.

## Architecture Variants

The codebase implements three main variants:

1. **TRM (Tiny Recursive Model)** - Main architecture (`models/recursive_reasoning/trm.py`)
2. **HRM (Hierarchical Reasoning Model)** - Baseline comparison (`models/recursive_reasoning/hrm.py`)
3. **TRM-SingleZ** - Simplified single-latent variant (`models/recursive_reasoning/trm_singlez.py`)
4. **TRM-Hier6** - Extended 6-level variant (`models/recursive_reasoning/trm_hier6.py`)
5. **Transformer Baseline** - Standard transformer for comparison (`models/recursive_reasoning/transformers_baseline.py`)

---

## Core TRM Architecture

### 1. High-Level Structure

The TRM consists of two main components wrapped in an Adaptive Computation Time (ACT) loop:

```
TinyRecursiveReasoningModel_ACTV1 (ACT Wrapper)
└── TinyRecursiveReasoningModel_ACTV1_Inner (Core Model)
    ├── Input Embeddings
    ├── Recursive Reasoning Layers
    └── Output Heads
```

**Reference**: `models/recursive_reasoning/trm.py:225-298` (outer wrapper), `models/recursive_reasoning/trm.py:118-223` (inner model)

### 2. Input Embeddings

The model processes inputs through multiple embedding layers:

#### Token Embeddings
```python
self.embed_tokens = CastedEmbedding(
    self.config.vocab_size,
    self.config.hidden_size,
    init_std=embed_init_std,
    cast_to=self.forward_dtype
)
```
**Reference**: `models/recursive_reasoning/trm.py:129`

- Uses truncated normal initialization with std = `1.0 / sqrt(hidden_size)`
- Cast to bfloat16 for efficiency
- Scaled by `sqrt(hidden_size)` during forward pass (`models/recursive_reasoning/trm.py:182`)

#### Puzzle Embeddings (Optional)
```python
self.puzzle_emb = CastedSparseEmbedding(
    self.config.num_puzzle_identifiers,
    self.config.puzzle_emb_ndim,
    batch_size=self.config.batch_size,
    init_std=0,
    cast_to=self.forward_dtype
)
```
**Reference**: `models/recursive_reasoning/trm.py:136-137`

- Zero-initialized sparse embeddings for puzzle-specific information
- Enables the model to learn task-specific representations
- Prepended to sequence: `[puzzle_emb, token_emb]` (`models/recursive_reasoning/trm.py:174`)
- Implemented with custom sparse embedding (`models/sparse_embedding.py:11-39`)

#### Position Encodings

Two options are supported:

**RoPE (Rotary Position Embeddings)**:
```python
self.rotary_emb = RotaryEmbedding(
    dim=self.config.hidden_size // self.config.num_heads,
    max_position_embeddings=self.config.seq_len + self.puzzle_emb_len,
    base=self.config.rope_theta
)
```
**Reference**: `models/recursive_reasoning/trm.py:140-143`, implementation at `models/layers.py:81-96`

**Learned Position Embeddings**:
```python
self.embed_pos = CastedEmbedding(
    self.config.seq_len + self.puzzle_emb_len,
    self.config.hidden_size,
    init_std=embed_init_std,
    cast_to=self.forward_dtype
)
# Applied as: embedding = 0.707106781 * (embedding + self.embed_pos.embedding_weight)
```
**Reference**: `models/recursive_reasoning/trm.py:144-146`, `models/recursive_reasoning/trm.py:179`

### 3. Recursive Reasoning Module

This is the core innovation of TRM. The model maintains two latent states:
- **z_H**: High-level reasoning state
- **z_L**: Low-level reasoning state

#### Block Architecture

Each reasoning block consists of:

1. **Optional MLP-Transpose (mlp_t) OR Self-Attention**
2. **Feed-Forward Network (SwiGLU)**
3. **Post-normalization (RMSNorm)**

**Reference**: `models/recursive_reasoning/trm.py:65-104`

```python
class TinyRecursiveReasoningModel_ACTV1Block(nn.Module):
    def forward(self, cos_sin: CosSin, hidden_states: torch.Tensor):
        if self.config.mlp_t:
            # MLP over sequence dimension
            hidden_states = hidden_states.transpose(1,2)
            out = self.mlp_t(hidden_states)
            hidden_states = rms_norm(hidden_states + out, variance_epsilon=self.norm_eps)
            hidden_states = hidden_states.transpose(1,2)
        else:
            # Self-Attention
            hidden_states = rms_norm(
                hidden_states + self.self_attn(cos_sin=cos_sin, hidden_states=hidden_states),
                variance_epsilon=self.norm_eps
            )
        # Feed-forward
        out = self.mlp(hidden_states)
        hidden_states = rms_norm(hidden_states + out, variance_epsilon=self.norm_eps)
        return hidden_states
```

**MLP-T Mode**: When `mlp_t=True`, the model uses an MLP over the sequence dimension instead of attention, operating on `(batch, hidden, seq_len)` instead of `(batch, seq_len, hidden)`. This is particularly effective for Sudoku tasks.

#### Attention Mechanism

Standard multi-head self-attention with optional RoPE:

**Reference**: `models/layers.py:99-135`

```python
class Attention(nn.Module):
    def forward(self, cos_sin: CosSin, hidden_states: torch.Tensor):
        qkv = self.qkv_proj(hidden_states)
        query, key, value = split_heads(qkv)

        # Apply RoPE if enabled
        if cos_sin is not None:
            query, key = apply_rotary_pos_emb(query, key, cos_sin)

        # Scaled dot-product attention
        attn_output = scaled_dot_product_attention(query, key, value, is_causal=False)
        return self.o_proj(attn_output)
```

- Non-causal attention (bidirectional)
- Uses PyTorch's scaled_dot_product_attention for efficiency

#### SwiGLU Feed-Forward Network

**Reference**: `models/layers.py:151-161`

```python
class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, expansion: float):
        super().__init__()
        inter = _find_multiple(round(expansion * hidden_size * 2 / 3), 256)
        self.gate_up_proj = CastedLinear(hidden_size, inter * 2, bias=False)
        self.down_proj = CastedLinear(inter, hidden_size, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)
```

- Gated Linear Unit with SiLU activation
- Intermediate dimension: `round(expansion * hidden_size * 2 / 3)` rounded to nearest multiple of 256
- More parameter-efficient than standard FFN

### 4. Recursive Reasoning Iterations

The key innovation is the **recursive refinement process**:

**Reference**: `models/recursive_reasoning/trm.py:196-222`

```python
def forward(self, carry, batch):
    input_embeddings = self._input_embeddings(batch["inputs"], batch["puzzle_identifiers"])

    z_H, z_L = carry.z_H, carry.z_L

    # (H_cycles - 1) iterations without gradient
    with torch.no_grad():
        for _H_step in range(self.config.H_cycles - 1):
            # L_cycles inner iterations
            for _L_step in range(self.config.L_cycles):
                z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
            # Update high-level state
            z_H = self.L_level(z_H, z_L, **seq_info)

    # Final iteration with gradient
    for _L_step in range(self.config.L_cycles):
        z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
    z_H = self.L_level(z_H, z_L, **seq_info)

    # Generate outputs
    output = self.lm_head(z_H)[:, self.puzzle_emb_len:]
    q_logits = self.q_head(z_H[:, 0])

    return new_carry, output, (q_halt_logits, q_continue_logits)
```

**Key Points**:
1. **H_cycles**: Number of high-level reasoning cycles (typically 3)
2. **L_cycles**: Number of low-level reasoning cycles per H-cycle (typically 4)
3. **Gradient Efficiency**: Only the last cycle computes gradients to save memory
4. **Input Injection**: Input embeddings are injected at each L-level update: `z_L = L_level(z_L, z_H + input_embeddings)`
5. **State Updates**:
   - L-level: `z_L ← L_level(z_L, z_H + x)`
   - H-level: `z_H ← L_level(z_H, z_L)`

### 5. Output Heads

#### Language Model Head
```python
self.lm_head = CastedLinear(self.config.hidden_size, self.config.vocab_size, bias=False)
output = self.lm_head(z_H)[:, self.puzzle_emb_len:]
```
**Reference**: `models/recursive_reasoning/trm.py:130`, `models/recursive_reasoning/trm.py:220`

- Linear projection from hidden states to vocabulary
- Skips puzzle embedding positions in output

#### Q-Learning Head (for ACT)
```python
self.q_head = CastedLinear(self.config.hidden_size, 2, bias=True)
q_logits = self.q_head(z_H[:, 0])  # Uses first position (puzzle embedding)
```
**Reference**: `models/recursive_reasoning/trm.py:131`, `models/recursive_reasoning/trm.py:221`

- Outputs halt/continue Q-values for adaptive computation
- Initialized to near-zero (bias=-5) for stable bootstrapping (`models/recursive_reasoning/trm.py:158-160`)

### 6. Adaptive Computation Time (ACT) Wrapper

The ACT wrapper enables dynamic computation depth:

**Reference**: `models/recursive_reasoning/trm.py:225-298`

```python
class TinyRecursiveReasoningModel_ACTV1(nn.Module):
    def forward(self, carry, batch):
        # Reset carry for newly started sequences
        new_inner_carry = self.inner.reset_carry(carry.halted, carry.inner_carry)

        # Forward pass
        new_inner_carry, logits, (q_halt_logits, q_continue_logits) = self.inner(...)

        # Halting logic
        new_steps = new_steps + 1
        is_last_step = new_steps >= self.config.halt_max_steps
        halted = is_last_step

        if self.training and (self.config.halt_max_steps > 1):
            # Halt based on Q-values
            if self.config.no_ACT_continue:
                halted = halted | (q_halt_logits > 0)  # Sigmoid-based halting
            else:
                halted = halted | (q_halt_logits > q_continue_logits)

            # Exploration: force minimum steps
            min_halt_steps = ...
            halted = halted & (new_steps >= min_halt_steps)

        return new_carry, outputs
```

**Halting Strategies**:
1. **no_ACT_continue=True** (default): Halt when sigmoid(q_halt) > 0.5
2. **no_ACT_continue=False**: Halt when q_halt > q_continue (Q-learning style)

**Exploration**: During training, randomly enforces minimum steps to encourage exploration (`models/recursive_reasoning/trm.py:286-287`)

---

## Architecture Variants Comparison

### TRM vs HRM

**HRM (Hierarchical Reasoning Model)**: `models/recursive_reasoning/hrm.py`

Key differences:
1. **Separate H and L levels**: HRM has distinct `H_level` and `L_level` modules with different parameters
   - `self.H_level = HierarchicalReasoningModel_ACTV1ReasoningModule(layers=[...H_layers...])`
   - `self.L_level = HierarchicalReasoningModel_ACTV1ReasoningModule(layers=[...L_layers...])`
   - **Reference**: `models/recursive_reasoning/hrm.py:148-149`

2. **Separate initialization**: Different initial states for H and L
   ```python
   self.H_init = nn.Buffer(...)
   self.L_init = nn.Buffer(...)
   ```
   - **Reference**: `models/recursive_reasoning/hrm.py:152-153`

3. **Iteration pattern**: All H-L iterations except last are no-grad
   ```python
   with torch.no_grad():
       for _H_step in range(self.config.H_cycles):
           for _L_step in range(self.config.L_cycles):
               if not ((_H_step == self.config.H_cycles - 1) and
                       (_L_step == self.config.L_cycles - 1)):
                   z_L = self.L_level(z_L, z_H + input_embeddings)
           if not (_H_step == self.config.H_cycles - 1):
               z_H = self.H_level(z_H, z_L)

   # Last step with gradient
   z_L = self.L_level(z_L, z_H + input_embeddings)
   z_H = self.H_level(z_H, z_L)
   ```
   - **Reference**: `models/recursive_reasoning/hrm.py:204-215`

**TRM Simplification**: Uses the same `L_level` module for both H and L updates, with the same parameters. This reduces model complexity while maintaining performance.

### TRM-SingleZ

**Reference**: `models/recursive_reasoning/trm_singlez.py`

Simplest variant with only one latent state:

```python
@dataclass
class TinyRecursiveReasoningModel_ACTV1InnerCarry:
    z_L: torch.Tensor  # Only one latent state
```

**Forward pass**:
```python
for _H_step in range(self.config.H_cycles - 1):
    for _L_step in range(self.config.L_cycles):
        z_L = self.L_level(z_L + input_embeddings)  # Direct input injection
    z_L = self.L_level(z_L)  # No input injection
```
- **Reference**: `models/recursive_reasoning/trm_singlez.py:205-212`

### TRM-Hier6

**Reference**: `models/recursive_reasoning/trm_hier6.py`

Extended variant with 6 low-level latent states:

```python
@dataclass
class TinyRecursiveReasoningModel_ACTV1InnerCarry:
    z_H: torch.Tensor
    z_L1, z_L2, z_L3, z_L4, z_L5, z_L6: torch.Tensor  # 6 L-level states
```

**Forward pass** aggregates all L-states:
```python
for _L_step in range(self.config.L_cycles):
    z_L_ = z_L[0] + z_L[1] + z_L[2] + z_L[3] + z_L[4] + z_L[5]
    z_L[_L_step] = self.L_level(z_L_, z_H + input_embeddings)

z_L_ = z_L[0] + z_L[1] + z_L[2] + z_L[3] + z_L[4] + z_L[5]
z_H = self.L_level(z_H, z_L_)
```
- **Reference**: `models/recursive_reasoning/trm_hier6.py:232-242`

Each L-state is updated once per cycle and contributes to the aggregated state.

### Transformer Baseline

**Reference**: `models/recursive_reasoning/transformers_baseline.py`

Standard transformer without hierarchical recursion:

```python
class Model_ACTV2_Inner(nn.Module):
    def forward(self, carry, batch):
        input_embeddings = self._input_embeddings(...)

        # Single-step update (no H/L cycles)
        z_H = self.H_level(carry.z_H, input_embeddings)

        output = self.lm_head(z_H)
        return new_carry, output, q_logits
```
- **Reference**: `models/recursive_reasoning/transformers_baseline.py:222-244`

No recursive iterations within each ACT step - just processes input → output.

---

## Supporting Components

### 1. Custom Layers

#### CastedLinear
**Reference**: `models/layers.py:44-60`

Custom linear layer with dynamic type casting:
```python
class CastedLinear(nn.Module):
    def forward(self, input: torch.Tensor):
        return F.linear(
            input,
            self.weight.to(input.dtype),
            bias=self.bias.to(input.dtype) if self.bias is not None else None
        )
```
- Weights stored in full precision but cast to input dtype (bfloat16) during forward
- Initialized with truncated LeCun normal: std = `1.0 / sqrt(in_features)`

#### CastedEmbedding
**Reference**: `models/layers.py:63-78`

Similar casting for embedding layers:
```python
class CastedEmbedding(nn.Module):
    def forward(self, input: torch.Tensor):
        return F.embedding(input, self.embedding_weight.to(self.cast_to))
```

#### RMSNorm
**Reference**: `models/layers.py:163-169`

Root Mean Square Layer Normalization:
```python
def rms_norm(hidden_states: torch.Tensor, variance_epsilon: float):
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.square().mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + variance_epsilon)
    return hidden_states.to(input_dtype)
```
- More efficient than LayerNorm (no mean centering)
- Used in post-norm configuration

### 2. Sparse Embeddings

**Reference**: `models/sparse_embedding.py`

#### CastedSparseEmbedding
```python
class CastedSparseEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, batch_size, ...):
        # Full embedding table
        self.weights = nn.Buffer(...)

        # Per-batch local copies (for gradient computation)
        self.local_weights = nn.Buffer(torch.zeros(batch_size, embedding_dim, requires_grad=True))
        self.local_ids = nn.Buffer(torch.zeros(batch_size, dtype=torch.int32))

    def forward(self, inputs):
        if not self.training:
            return self.weights[inputs]

        # Copy relevant embeddings to local buffer
        self.local_weights.copy_(self.weights[inputs])
        self.local_ids.copy_(inputs)
        return self.local_weights
```
- **Reference**: `models/sparse_embedding.py:11-39`

Only stores gradients for embeddings actually used in the batch.

#### CastedSparseEmbeddingSignSGD_Distributed
**Reference**: `models/sparse_embedding.py:41-133`

Custom optimizer for sparse embeddings:
```python
def _sparse_emb_signsgd_dist(local_weights_grad, local_ids, weights, lr, weight_decay, world_size):
    # All-gather gradients across GPUs
    all_weights_grad = gather(local_weights_grad)
    all_ids = gather(local_ids)

    # Unique IDs and aggregate gradients
    grad_ids, inv = all_ids.unique(return_inverse=True)
    grad = scatter_add(all_weights_grad, inv)

    # SignSGD with weight decay
    weights[grad_ids].mul_(1.0 - lr * weight_decay).add_(torch.sign(grad), alpha=-lr)
```

Uses sign of gradient instead of magnitude (similar to Adam for sparse updates).

### 3. Initialization

#### Truncated Normal Initialization
**Reference**: `models/common.py:7-32`

```python
def trunc_normal_init_(tensor, std=1.0, lower=-2.0, upper=2.0):
    # JAX-style truncated normal (correct std computation)
    # Truncates to [-2σ, 2σ] by default
    ...
```

Used for all parameter initialization to prevent extreme values while maintaining correct variance.

---

## Training Infrastructure

### 1. Configuration

**Reference**: `pretrain.py:28-85`

```python
class PretrainConfig(pydantic.BaseModel):
    arch: ArchConfig                    # Model architecture config
    data_paths: List[str]                # Training data paths

    # Optimization
    global_batch_size: int
    lr: float
    lr_min_ratio: float
    lr_warmup_steps: int
    weight_decay: float
    beta1: float
    beta2: float

    # Puzzle embeddings (separate optimizer)
    puzzle_emb_lr: float
    puzzle_emb_weight_decay: float

    # EMA
    ema: bool = False
    ema_rate: float = 0.999
```

### 2. Model Loading

**Reference**: `pretrain.py` (not shown in excerpt)

Models are dynamically loaded based on configuration:
```python
model_class = load_model_class(config.arch.name)
model = model_class(config_dict)
```

### 3. Typical Hyperparameters

From README experiments:

**ARC-AGI**:
```bash
arch=trm
arch.L_layers=2
arch.H_cycles=3
arch.L_cycles=4
lr=1e-4 (default)
weight_decay=1.0 (default)
```

**Sudoku**:
```bash
arch.mlp_t=True
arch.pos_encodings=none
arch.L_layers=2
arch.H_cycles=3
arch.L_cycles=6
lr=1e-4
weight_decay=1.0
```

---

## Key Architectural Innovations

### 1. Parameter Sharing
TRM uses the same `L_level` reasoning module for both high-level and low-level updates, unlike HRM which has separate modules. This reduces parameters while maintaining recursive reasoning capability.

**Code Evidence**:
- TRM: Single `self.L_level` (`models/recursive_reasoning/trm.py:150`)
- HRM: Separate `self.H_level` and `self.L_level` (`models/recursive_reasoning/hrm.py:148-149`)

### 2. Gradient-Efficient Training
Only the last reasoning cycle computes gradients, while previous cycles run in `torch.no_grad()`. This enables deep recursive reasoning without memory explosion.

**Reference**: `models/recursive_reasoning/trm.py:208-216`

### 3. Input Injection at L-Level
Input embeddings are continuously injected at each L-level update: `z_L = L_level(z_L, z_H + input_embeddings)`. This ensures the model doesn't "forget" the original input during recursive refinement.

**Reference**: `models/recursive_reasoning/trm.py:211`, `models/recursive_reasoning/trm.py:215`

### 4. Adaptive Computation with Q-Learning
Uses Q-learning to learn when to halt computation, enabling variable-depth reasoning:

- **Halt Q-value**: Estimates value of stopping now
- **Continue Q-value**: Estimates value of continuing
- **Exploration**: Random minimum steps during training

**Reference**: `models/recursive_reasoning/trm.py:267-296`

### 5. Post-Normalization
Uses RMSNorm after each sublayer (post-norm) rather than pre-norm. Combined with careful initialization, this enables stable deep recursion.

**Reference**: `models/recursive_reasoning/trm.py:96`, `models/recursive_reasoning/trm.py:103`

### 6. MLP-Transpose Mode
Optional mode where MLP operates over the sequence dimension instead of using attention. Particularly effective for structured tasks like Sudoku.

**Reference**: `models/recursive_reasoning/trm.py:93-97`

### 7. Zero-Initialized Puzzle Embeddings
Task-specific embeddings initialized to zero, allowing the model to learn task-specific information without interfering with pretrained patterns.

**Reference**: `models/recursive_reasoning/trm.py:136-137` (init_std=0)

---

## Model Size Analysis

For typical configuration (hidden_size=512, expansion=2.5, num_heads=8, L_layers=2):

**Per L_layer block**:
- Attention QKV: 512 × (512 + 2×512) = 786k
- Attention O: 512 × 512 = 262k
- SwiGLU gate+up: 512 × 2×(round(512×2.5×2/3)≈850) = 870k
- SwiGLU down: 850 × 512 = 435k
- **Total per block**: ~2.35M parameters

**With L_layers=2**: ~4.7M parameters in reasoning layers

**Embeddings**:
- Token embeddings: vocab_size × 512
- Position embeddings (if learned): seq_len × 512
- Output head: 512 × vocab_size (often tied with input embeddings)
- Puzzle embeddings: num_puzzles × puzzle_emb_ndim (sparse, ~0.5M typical)

**Total**: ~7M parameters for ARC configuration

---

## Summary

The Tiny Recursive Model achieves strong performance through:

1. **Recursive refinement**: Iteratively improves latent states (z_H, z_L) over multiple cycles
2. **Parameter efficiency**: Shares reasoning module across H and L levels
3. **Memory efficiency**: Gradients only on last cycle
4. **Adaptive computation**: Learns when to halt via Q-learning
5. **Continuous input grounding**: Input injection at each L-level update
6. **Flexible architecture**: Supports both attention and MLP-transpose modes

The architecture proves that "less is more" - recursive reasoning with a tiny model can match or exceed the performance of much larger models on complex reasoning tasks.

---

## References to Key Files

- **Main TRM**: `models/recursive_reasoning/trm.py`
- **HRM Baseline**: `models/recursive_reasoning/hrm.py`
- **TRM-SingleZ**: `models/recursive_reasoning/trm_singlez.py`
- **TRM-Hier6**: `models/recursive_reasoning/trm_hier6.py`
- **Transformer Baseline**: `models/recursive_reasoning/transformers_baseline.py`
- **Layer Components**: `models/layers.py`
- **Sparse Embeddings**: `models/sparse_embedding.py`
- **Common Utilities**: `models/common.py`
- **Training Script**: `pretrain.py`
- **Project README**: `README.md`
