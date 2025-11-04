# Sudoku Task Documentation

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
  - [Dataset Source](#dataset-source)
  - [Dataset Creation](#dataset-creation)
  - [Data Augmentation](#data-augmentation)
  - [Dataset Format](#dataset-format)
- [Model Architecture](#model-architecture)
  - [TRM Architecture](#trm-architecture)
  - [Recursive Reasoning Process](#recursive-reasoning-process)
- [Training](#training)
  - [Configuration Parameters](#configuration-parameters)
  - [Loss Functions](#loss-functions)
  - [Optimization](#optimization)
- [Running Experiments](#running-experiments)
- [Technical Implementation Details](#technical-implementation-details)
- [Results](#results)

## Overview

The Sudoku task in the Tiny Recursive Models (TRM) project demonstrates how a small recursive reasoning model (7M parameters) can solve extremely difficult Sudoku puzzles. The task uses the **Sudoku-Extreme** dataset, which contains puzzles with high difficulty ratings.

The key innovation is using **recursive reasoning** where the model iteratively refines its predictions through multiple reasoning cycles, allowing it to solve complex logical puzzles without requiring massive model sizes.

## Dataset

### Dataset Source

The Sudoku dataset is built from the Hugging Face repository: **`sapientinc/sudoku-extreme`**

This dataset contains:
- Sudoku puzzles with extreme difficulty ratings
- Source attribution for each puzzle
- Difficulty ratings for filtering
- CSV format with puzzle and solution strings

### Dataset Creation

The dataset is created using `dataset/build_sudoku_dataset.py`. Key features:

**Configuration Options** (`DataProcessConfig`):
```python
source_repo: str = "sapientinc/sudoku-extreme"          # HuggingFace dataset repo
output_dir: str = "data/sudoku-extreme-full"            # Output directory
subsample_size: Optional[int] = None                     # Subsample training set
min_difficulty: Optional[int] = None                     # Filter by difficulty
num_aug: int = 0                                         # Number of augmentations
```

**Processing Steps**:
1. **Download**: Fetches CSV files (train.csv, test.csv) from Hugging Face
2. **Parse**: Reads puzzles and solutions (81 characters each, representing 9x9 grid)
3. **Filter**: Optionally filters by minimum difficulty rating
4. **Subsample**: Optionally subsamples training data to specified size
5. **Augment**: Generates augmented versions with symmetry transformations
6. **Save**: Stores as numpy arrays with metadata

**Example Command**:
```bash
# Create dataset with 1000 examples and 1000 augmentations per example
python dataset/build_sudoku_dataset.py \
  --output-dir data/sudoku-extreme-1k-aug-1000 \
  --subsample-size 1000 \
  --num-aug 1000
```

### Data Augmentation

The Sudoku augmentation (`shuffle_sudoku` function) preserves puzzle validity while creating variations:

**Transformations Applied**:
1. **Digit Permutation**: Random mapping of digits 1-9 (blanks remain 0)
2. **Transpose**: Random transposition of the entire board
3. **Row Permutation**:
   - Shuffle 3 bands (groups of 3 rows)
   - Within each band, shuffle the 3 rows
4. **Column Permutation**:
   - Shuffle 3 stacks (groups of 3 columns)
   - Within each stack, shuffle the 3 columns

These transformations are **valid Sudoku operations** that preserve:
- The logical structure of the puzzle
- Row, column, and 3x3 box constraints
- The solution validity

**Implementation Details**:
```python
def shuffle_sudoku(board: np.ndarray, solution: np.ndarray):
    # 1. Random digit mapping (1-9 permutation, 0 unchanged)
    digit_map = np.pad(np.random.permutation(np.arange(1, 10)), (1, 0))

    # 2. Random transpose decision
    transpose_flag = np.random.rand() < 0.5

    # 3. Valid row permutation (preserve 3x3 blocks)
    bands = np.random.permutation(3)  # Shuffle bands
    row_perm = np.concatenate([b * 3 + np.random.permutation(3) for b in bands])

    # 4. Valid column permutation (preserve 3x3 blocks)
    stacks = np.random.permutation(3)  # Shuffle stacks
    col_perm = np.concatenate([s * 3 + np.random.permutation(3) for s in stacks])

    # Apply transformations to both board and solution
    # ...
```

### Dataset Format

**Output Structure**:
```
data/sudoku-extreme-1k-aug-1000/
├── train/
│   ├── dataset.json              # Metadata
│   ├── all__inputs.npy           # Input puzzles (N, 81)
│   ├── all__labels.npy           # Solutions (N, 81)
│   ├── all__puzzle_indices.npy  # Puzzle boundaries
│   ├── all__group_indices.npy   # Group boundaries
│   └── all__puzzle_identifiers.npy  # Puzzle IDs
├── test/
│   └── (same structure as train)
└── identifiers.json              # Identifier mapping
```

**Data Encoding**:
- Sudoku cells are represented as integers: 1-10
  - `1` = blank cell (used as padding token)
  - `2-10` = digits 0-9 (shifted by 1)
- Input shape: `(num_examples, 81)` - flattened 9x9 grids
- Labels shape: `(num_examples, 81)` - flattened solutions

**Metadata** (`PuzzleDatasetMetadata`):
```python
seq_len: 81                    # Sequence length (9x9 flattened)
vocab_size: 11                 # PAD + "0" through "9"
pad_id: 0                      # Padding token ID
ignore_label_id: 0            # Label to ignore in loss
blank_identifier_id: 0        # Blank puzzle identifier
num_puzzle_identifiers: 1     # Number of unique puzzles
total_groups: int             # Total puzzle groups
mean_puzzle_examples: 1.0     # Average examples per puzzle
total_puzzles: int            # Total number of puzzles
sets: ["all"]                 # Dataset splits
```

## Model Architecture

### TRM Architecture

The Tiny Recursive Model (TRM) for Sudoku uses the following architecture:

**Core Configuration** (from `config/arch/trm.yaml`):
```yaml
name: recursive_reasoning.trm@TinyRecursiveReasoningModel_ACTV1

# Recursive cycles
H_cycles: 3      # High-level reasoning cycles
L_cycles: 6      # Low-level reasoning cycles per H-cycle

# Network depth
H_layers: 0      # High-level layers (not used in Sudoku)
L_layers: 2      # Low-level transformer/MLP layers

# Architecture size
hidden_size: 512      # Hidden dimension
num_heads: 8          # Attention heads
expansion: 4          # MLP expansion factor
puzzle_emb_ndim: 512  # Puzzle embedding dimension

# Variants
mlp_t: False          # Use MLP instead of attention
pos_encodings: rope   # Positional encoding type (rope/learned/none)
forward_dtype: bfloat16  # Computation dtype
```

**Model Size**: ~7M parameters

### Recursive Reasoning Process

The TRM model uses **Adaptive Computation Time (ACT)** to dynamically determine how many reasoning steps are needed:

**Architecture Components**:

1. **Embedding Layer**:
   - Token embeddings: Maps input tokens (1-10) to hidden dimension
   - Puzzle embeddings: Learnable embeddings per puzzle (optional)
   - Position encodings: RoPE (Rotary Position Embeddings) by default

2. **Recursive Reasoning Module** (`L_level`):
   - Stack of L_layers transformer blocks (or MLP blocks if `mlp_t=True`)
   - Each block contains:
     - Self-attention (or MLP-T for transpose MLP)
     - SwiGLU feed-forward network
     - RMSNorm after each component

3. **Output Heads**:
   - **LM Head**: Predicts next digit (logits over vocab)
   - **Q-Halt Head**: Decides whether to halt reasoning (binary classification)

**Forward Pass**:
```
For k = 1 to halt_max_steps (max 16):
  For h = 1 to H_cycles (3):
    For l = 1 to L_cycles (6):
      z_L = L_level(x, y, z_L)  # Update low-level latent
    y = update_answer(y, z_L)    # Update answer

  # Check if should halt
  if q_halt(z_L) > threshold or all_correct:
    break
```

**Key Features**:
- **Non-autoregressive**: Predicts all 81 cells simultaneously
- **Iterative refinement**: Updates predictions through multiple cycles
- **Early stopping**: Halts when confident about solution
- **Parameter sharing**: Same layers used across all cycles (tiny model size)

## Training

### Configuration Parameters

**Training Configuration for Sudoku** (from README.md):

**Data Configuration**:
```yaml
data_paths: ["data/sudoku-extreme-1k-aug-1000"]
evaluators: []  # No evaluators for Sudoku (unlike ARC)
```

**Training Hyperparameters**:
```yaml
global_batch_size: varies      # Depends on GPU (e.g., 768 for multi-GPU)
epochs: 50000                  # Training epochs
eval_interval: 5000            # Evaluate every N epochs

lr: 1e-4                       # Learning rate
lr_min_ratio: 1.0              # Min LR ratio (no decay)
lr_warmup_steps: 2000          # Warmup steps

weight_decay: 1.0              # Weight decay (high!)
beta1: 0.9                     # Adam beta1
beta2: 0.95                    # Adam beta2

puzzle_emb_lr: 1e-4            # Puzzle embedding LR
puzzle_emb_weight_decay: 1.0   # Puzzle embedding weight decay
```

**Model-Specific Settings**:
```yaml
arch.L_layers: 2               # 2 transformer layers
arch.H_cycles: 3               # 3 high-level cycles
arch.L_cycles: 6               # 6 low-level cycles per H-cycle
arch.pos_encodings: none       # No positional encodings (for MLP variant)
arch.mlp_t: True               # Use MLP-T instead of attention (optional)
ema: True                      # Use Exponential Moving Average
ema_rate: 0.999               # EMA decay rate
```

### Loss Functions

The model uses a composite loss with two components:

**1. Language Modeling Loss** (`lm_loss`):
```python
lm_loss = stablemax_cross_entropy(logits, labels)
```
- **StableMax Cross-Entropy**: More numerically stable than softmax
- Applied to predicted vs. ground-truth digits
- Masked to ignore padding tokens
- Per-sequence normalization

**StableMax Function**:
```python
def s(x, epsilon=1e-30):
    return torch.where(x < 0, 1/(1-x+epsilon), x+1)

def log_stablemax(x, dim=-1):
    s_x = s(x)
    return torch.log(s_x / torch.sum(s_x, dim=dim, keepdim=True))
```

**2. Q-Halt Loss** (`q_halt_loss`):
```python
q_halt_loss = F.binary_cross_entropy_with_logits(
    q_halt_logits,
    sequence_is_correct.float()
)
```
- Trains the model to halt when solution is correct
- Binary classification: halt (1) or continue (0)
- Based on whether entire sequence matches ground truth

**Combined Loss**:
```python
total_loss = lm_loss + 0.5 * q_halt_loss
```

### Optimization

**Optimizer**: AdamATan2 (custom Adam variant)
- Separate learning rates for:
  - Model parameters: `lr=1e-4`
  - Puzzle embeddings: `puzzle_emb_lr=1e-4`

**Learning Rate Schedule**:
- Linear warmup: 2000 steps
- Constant LR after warmup (no decay for Sudoku)

**Regularization**:
- High weight decay: 1.0 (both model and embeddings)
- EMA (Exponential Moving Average) with rate 0.999
- Gradient clipping: 1.0

**Data Loading** (`puzzle_dataset.py`):
- Custom `PuzzleDataset` class (IterableDataset)
- Memory-mapped arrays for inputs/labels (efficient for large datasets)
- Dynamic batching with puzzle grouping
- Automatic padding to batch size
- Multi-GPU distributed support

## Running Experiments

### Two Variants: Attention-based vs MLP-based

**1. MLP-T Variant** (Transpose MLP):
```bash
run_name="pretrain_mlp_t_sudoku"
python pretrain.py \
  arch=trm \
  data_paths="[data/sudoku-extreme-1k-aug-1000]" \
  evaluators="[]" \
  epochs=50000 eval_interval=5000 \
  lr=1e-4 puzzle_emb_lr=1e-4 \
  weight_decay=1.0 puzzle_emb_weight_decay=1.0 \
  arch.mlp_t=True arch.pos_encodings=none \
  arch.L_layers=2 \
  arch.H_cycles=3 arch.L_cycles=6 \
  +run_name=${run_name} ema=True
```

**2. Attention Variant**:
```bash
run_name="pretrain_att_sudoku"
python pretrain.py \
  arch=trm \
  data_paths="[data/sudoku-extreme-1k-aug-1000]" \
  evaluators="[]" \
  epochs=50000 eval_interval=5000 \
  lr=1e-4 puzzle_emb_lr=1e-4 \
  weight_decay=1.0 puzzle_emb_weight_decay=1.0 \
  arch.L_layers=2 \
  arch.H_cycles=3 arch.L_cycles=6 \
  +run_name=${run_name} ema=True
```

**Runtime**: < 36 hours on 1 L40S GPU

### Multi-GPU Training

For faster training with multiple GPUs:
```bash
torchrun --nproc-per-node 4 \
  --rdzv_backend=c10d \
  --rdzv_endpoint=localhost:0 \
  --nnodes=1 \
  pretrain.py \
  [... same parameters as above ...]
```

### Logging

Training uses **Weights & Biases (wandb)** for logging:
- Login: `wandb login YOUR-LOGIN`
- Logged metrics:
  - `lm_loss`: Language modeling loss
  - `q_halt_loss`: Halting prediction loss
  - `accuracy`: Per-cell accuracy
  - `exact_accuracy`: Entire puzzle correct
  - `q_halt_accuracy`: Halting decision accuracy
  - `steps`: Average reasoning steps used

## Technical Implementation Details

### Code Organization

**Main Files**:
- `dataset/build_sudoku_dataset.py`: Dataset creation and augmentation
- `puzzle_dataset.py`: Dataset loading and batching
- `pretrain.py`: Training loop and optimization
- `models/recursive_reasoning/trm.py`: TRM model implementation
- `models/losses.py`: Loss functions (StableMax, ACT losses)
- `models/layers.py`: Building blocks (Attention, SwiGLU, RoPE)
- `config/arch/trm.yaml`: Architecture configuration

### Key Design Decisions

**1. Non-Autoregressive Generation**:
- Unlike language models, predicts all 81 cells simultaneously
- More efficient for structured tasks like Sudoku
- Leverages parallel nature of modern GPUs

**2. Parameter Sharing**:
- Same layers used across all reasoning cycles
- Drastically reduces parameter count
- Encourages learning general reasoning patterns

**3. Adaptive Computation Time (ACT)**:
- Model learns when to stop reasoning
- Saves computation on easier puzzles
- Improves performance on harder puzzles by allowing more steps

**4. High Weight Decay**:
- Very high weight decay (1.0) for Sudoku
- Prevents overfitting on the relatively small dataset
- Encourages learning generalizable logic patterns

**5. Data Augmentation**:
- Massive augmentation (1000x) to combat overfitting
- Generates valid Sudoku transformations
- Allows training on only 1000 base examples

### Puzzle Embeddings

**Purpose**: Per-puzzle learned representations
- Dimension: `puzzle_emb_ndim=512`
- Initialized to zero
- Trained with separate learning rate
- Allows model to adapt to specific puzzle characteristics

**Implementation** (`models/sparse_embedding.py`):
- Sparse embeddings: Only stores embeddings for seen puzzles
- Efficient for large number of puzzles
- Supports distributed training

### Halting Mechanism

**Exploration vs. Exploitation**:
- Training: `halt_exploration_prob=0.1` (10% random halting)
- Inference: Greedy halting based on Q-values

**Q-Learning Setup**:
- Q-halt: Predicts if solution is correct → should halt
- Binary classification problem
- Trained with BCE loss against ground truth correctness

**No Q-Continue Loss**:
- Config: `no_ACT_continue=True`
- Simplification of original ACT
- Only uses halt signal (not continue signal)
- More intuitive and works better in practice

## Results

The TRM model achieves impressive results on Sudoku-Extreme:

**Model Performance**:
- Successfully solves extremely difficult Sudoku puzzles
- Uses only ~7M parameters
- Demonstrates emergent logical reasoning capabilities
- Average reasoning steps: varies by puzzle difficulty

**Key Insights**:
- **Recursive reasoning works**: Small models can solve complex logical puzzles
- **Parameter efficiency**: Don't always need large models for hard tasks
- **Iterative refinement**: Gradually improving predictions is effective
- **Learned halting**: Model learns to stop when confident

**Comparison to Alternatives**:
- Traditional Solvers: Rule-based, not learned
- Large Language Models: Require billions of parameters
- TRM: Tiny (7M params), learned, generalizable

---

## Summary

The Sudoku task in TRM demonstrates that:
1. **Small models can reason**: 7M parameters is enough for complex logic
2. **Recursive refinement works**: Iteratively improving predictions is powerful
3. **Smart augmentation matters**: Valid transformations enable training on small datasets
4. **Adaptive computation helps**: Learning when to stop improves efficiency and accuracy

This approach has implications beyond Sudoku, showing that **"less is more"** - recursive reasoning with tiny networks can achieve impressive results on challenging reasoning tasks without massive computational resources.

## References

- **Paper**: [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871)
- **Dataset**: [sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme)
- **Base Code**: Adapted from [Hierarchical Reasoning Model](https://github.com/sapientinc/HRM)
