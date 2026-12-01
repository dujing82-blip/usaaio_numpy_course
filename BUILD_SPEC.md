# How this course is built

This guide is for people who maintain the course. If you’re here to practice, start with the [README](README.md) and the [student notebooks](notebooks/).

The course is for beginners preparing for the USA AI Olympiad. It starts with array shapes and builds up to linear algebra, AI models, and timed practice. The topic and problem labels came from a course map of the 2024 IAIO, 2025 USA-NA-AIO, and 2026 USAAIO Round 1 materials. They are a guide to related past problems, not a claim that the course covers every future exam.

## 1. Topic map

Each row connects a topic code with the operations students practice and the past problems it draws on. The same codes appear in the notebooks.

### A. Arrays and shapes
| id | Topic | Operations | Past problems |
|---|---|---|---|
| A1 | Read an array’s shape, number of axes, size, and data type | `np.array`, `.shape`, `.ndim`, `.size`, `.dtype`, `.astype`, `torch.tensor`, `.float()` | 2025 R1 P1.9 (int32 output), P2.12 (print ndim and shape), R2 P1.3, P3.4 |
| A2 | Create arrays with preset or random values | `zeros/ones/eye/arange/linspace`, `np.random.seed/randn/rand/permutation`, `np.random.seed()` reset, `torch.manual_seed/randn/rand/linspace/meshgrid` | 2026 Sample P4.1, 2025 R1 P2.4, P2.12, R2 P1.4–1.7, P3.2 |
| A3 | Select values, rows, and columns | `X[i]`, `X[:, j]`, `X[a:b, c:d]`, negative indices, `...`, boolean masks `arr[arr > 1] = 100`, fancy indexing with a permutation, `.iloc` | 2026 Sample P4.5, P9.14; 2025 R1 P3.8; R2 P1.10 (`[:, 0]`, `[:, 1]`) |
| A4 | Change the shape without reordering values | `reshape`, `reshape(-1, 1)`, `flatten`, `squeeze`, `expand_dims` / `[:, None]` / `np.newaxis`, `.view`, `.unsqueeze` | 2026 Sample P4.2–4.3; 2025 R1 P1.9, P2.9, P2.13; R2 P1.6, P1.12 |
| A5 | Reorder axes with transpose | `.T`, `swapaxes`, `np.transpose(x, axes)`, `permute`, `transpose(-2, -1)` | 2026 Sample P4.4; 2025 R2 P2.5, P2.7, P2.13, P3.4 |
| A6 | Join arrays along an existing or new axis | `np.stack`, `np.concatenate(axis=)`, `torch.stack`, `torch.cat`, column-of-ones trick, `[W] * k` copies | 2025 R1 P3.9; R2 P1.6–1.7, P1.12, P2.10, P2.13, P3.4, P3.9 |

### B. Elementwise operations and broadcasting
| id | Topic | Operations | Past problems |
|---|---|---|---|
| B1 | Apply the same operation to each entry | `+ - * / **`, `np.exp/log/sqrt/sin/tanh`, `np.maximum(0, x)`, `torch.max(torch.zeros_like(x), x)`, sigmoid / ReLU / softmax in one line | 2025 R1 P2.10, P2.12, P3.16; 2026 Sample P10 |
| B2 | Work with arrays of different shapes | right-aligned shape matching, length-1 stretching, `(N,1)` vs `(1,N)`, `x[..., None] * W.T` | 2025 R1 P2.3, P2.9; R2 P2.7 (size-1 head axis), P2.10 (`S.reshape(-1,1) * V`) |
| B3 | Compare every pair of entries or rows | `x[:, None] * x[None, :]`, `W[:, None, :] * W[None, :, :]` summed on the last axis | 2026 Sample P5.5; 2026 R1 P5.7 |
| B4 | Combine values along one axis | `sum/mean/max/min/argmax/argmin/prod` with `axis=` and `keepdims=True`; `dim=` in torch | 2025 R1 P1.9, P2.3, P3.17; 2026 Sample P9.8, P11; R2 P1.9 (`torch.sum` before `autograd.grad`) |
| B5 | Measure vector lengths and make unit vectors | `np.sqrt(np.sum(v**2, axis=1, keepdims=True))`, `torch.norm(dim=-1, keepdim=True)` | 2026 R1 P5.4; 2025 R2 P3.15; 2026 Sample P7.3 |
| B6 | Use True/False arrays to select, count, and classify | `(a == b).mean()` accuracy, `np.sum(mask)`, `np.where(p >= 0.5, 1, 0)`, `&` and `\|` with pandas, `(x >= 0).float()`, `torch.prod(dim=1)` as AND | 2025 R1 P3.17; 2026 Sample P9.7, P9.11, P11; 2026 R1 P7.1, P7.4 |

### C. Dot product, matmul, transpose
| id | Topic | Operations | Past problems |
|---|---|---|---|
| C1 | Use dot products to compare vectors | `np.dot`, `x @ y`, `np.sum(x*y)`, cosine similarity | 2026 Sample P1.2, P7.3; 2026 R1 P2.2, P5.5 |
| C2 | Multiply a matrix by a vector or another matrix | `W @ x`, `A @ B`, `np.matmul`, `(M,N)@(N,P)→(M,P)`, `*` vs `@` | 2025 R1 P2.1, P3.17; 2026 R1 P3.1 |
| C3 | Transpose a matrix and compare rows or columns | `A.T == A`, `X.T @ X`, `X @ X.T`, `X.T @ r` as a weighted sum over samples | 2025 R1 P1.3, P1.4, P3.12–3.13; 2026 Sample P5.3–5.4 |
| C4 | Reproduce matrix products with multiplication and sums | `np.sum(X * theta, axis=1)`, `np.sum(r[:, None] * X, axis=0)` | **2026 R1 P4.2 (15 pts)**, P5.7 |
| C5 | Multiply many matrices in a batch | `(B,H,L1,d) @ (B,H,d,L2)`, `transpose(-2,-1)`, broadcasting over batch axes | 2025 R2 P2.5, P2.7, P2.13 |
| C6 | Use diagonals, identity matrices, and outer products | `np.eye`, `np.diag` (both directions), `np.trace`, `np.fill_diagonal`, permutation matrices, `np.outer`, rank-1 terms `Σ uᵢvᵢᵀ` | 2026 Sample P2; 2026 R1 P3.1–3.2; 2025 R1 P3.17 (`np.diag`) |

### D. Linear-algebra toolbox
| id | Topic | Operations | Past problems |
|---|---|---|---|
| D1 | Project a vector and find the boundary between points | `np.linalg.norm`, `(x @ e) * e`, `x - proj`, midpoint hyperplane | 2026 Sample P1, P7; 2026 R1 P2 |
| D2 | Solve systems of equations and check rank | `np.linalg.solve`, `np.linalg.inv`, `det`, `matrix_rank`, Newton step `inv(H) @ grad` | 2024 IAIO Q6.3; 2025 R1 P3.15, P3.17 |
| D3 | Use eigenvalues and eigenvectors to understand matrix powers | 2×2 by hand, `np.linalg.eigh/eig`, `Q @ diag(λ**n) @ Q.T`, `lam ** idx[:, None]` | 2025 R1 P1.5–1.9; 2026 R1 P5.12 |
| D4 | Break a matrix into singular vectors and values (SVD) | `np.linalg.svd(W, full_matrices=False)` → `(U, s, Vt)`, `WWᵀ = UΣ²Uᵀ`, matrix rank, and squared Frobenius norms: `Σσ²` for `W` and `Σσ⁴` for `W @ W.T` | 2026 R1 P5.11–5.13; 2026 Sample P5.4; 2025 R2 P2.8–2.10 |
| D5 | Keep the strongest directions to approximate a matrix | `U[:, :r] * s[:r]`, relative squared error for `W @ W.T`: `1 − Σ_{i<r} σᵢ⁴ / Σ σᵢ⁴`, error-vs-r plot, factor pair `W_UM @ W_DKV` | 2026 R1 P5.14–5.15; 2025 R2 P2.9–2.10 |

### E. Where it shows up in AI
| id | Topic | Operations | Past problems |
|---|---|---|---|
| E1 | Build linear layers with optional biases | `x @ W.T + b` for any leading dims, `nn.Linear` weight `(out, in)`, parameter counting, tied weights `WᵀW` | 2025 R1 P2.1–2.9; 2026 R1 P7.2–7.3; 2024 IAIO Q4 |
| E2 | Update model weights using the gradient | `Xᵀ(y − Xθ)`, one loop over iterations, loss history plot | 2026 R1 P4.2; 2025 R1 P3.15–3.17; 2026 Sample P6.2 |
| E3 | Fit a logistic regression classifier | `sigmoid(X @ beta)`, `X.T @ (z − y)`, `X.T @ diag(z(1−z)) @ X`, GD and Newton, `np.where` threshold, accuracy | 2025 R1 P3.10–3.18 |
| E4 | Build attention with multiple or shared heads | head split `reshape + permute`, `Q @ Kᵀ / √d`, `softmax(dim=-1)`, `@ V`, merge heads, `nn.Linear(bias=False)`, `nn.Parameter` | 2025 R2 P2.2–2.14 |
| E5 | Measure similarities, distances, and nearest neighbors | `W @ W.T`, `fill_diagonal(-inf)`, `argmax(axis=1)`, `‖a‖²+‖b‖²−2abᵀ`, `argsort`, k-means assignment and centroid update | 2026 R1 P5.8–5.9, P9; 2024 IAIO Q3; 2026 Sample P13 |
| E6 | Convert images to channel-first batches | `np.array(PIL)`, `torch.from_numpy`, `permute(2,0,1)`, scaling to `[-1,1]`, `torch.stack`, `(B,C,H,W)`, conv parameter counts | 2025 R2 P3.4–3.5; 2026 Sample P12; 2026 R1 P6, P8 |
| E7 | Use PyTorch tensors, gradients, models, and data loaders | `requires_grad`, `autograd.grad(torch.sum(f), x, create_graph=True)`, `.detach()`, `.item()`, `torch.no_grad()`, `.to(device)`, `nn.Module`/`forward`, `Dataset`/`DataLoader`, padding + attention masks | 2025 R2 P1.4–1.12, P3.8–3.16; 2025 R1 P2.5–2.13 |

### F. How the rules work

Exercise rules can restrict loops, imports, matrix products, or other operations. The grader checks common violations in the submitted code. Students still review written reasoning, plot styling, and the rule to use only the Setup imports. See the [mock exam rules](notebooks/MOCK_RULES.md) for the student version.

## 2. Where to make a change

| If you want to change… | Edit… |
|---|---|
| A lesson’s task, shapes, and two hints | `scripts/lesson_exercises.txt` |
| A chapter introduction, code docstring, or shared instructions | `scripts/lesson_copy.py` |
| The notebook layout, source labels, difficulty, or mock points | `scripts/build_notebooks.py` and the source table below |
| Reference answers, test cases, or rules | `usaaio_check/catalog.py` |
| How answers are compared and how feedback is shown | `usaaio_check/checker.py` and `usaaio_check/exercise_tests.py` |
| Generated practice data | `usaaio_check/datasets.py` |

Run `python -m scripts.build_notebooks` after changing notebook text or the exercise catalog. This rebuilds `notebooks/`, `solutions/`, and `exercise_manifest.json`. Each student notebook opens in Colab on a CPU. Setup installs the grading tools, and the practice data is generated locally.

## 3. What the grader checks

An exercise has one or more functions or methods to check. Each checked part has at least two test cases. The grader compares its output with a reference answer, or uses a custom check when there is more than one valid answer. For example, an eigenvector can change sign without changing the matrix it reconstructs. The grader also checks task-specific restrictions and asks students to fix any cases that fail.

## 4. What an exercise looks like

Each exercise describes the task, expected shapes, and rules. A separate notes cell gives students room to predict shapes and explain their work. Then come the answer cell, the grader, and two hints students can expand if they get stuck. Plots appear after the corresponding exercise passes. The `solutions/` version uses the same explanations with the reference code filled in.

Use one star for one main operation, two stars when the student needs to reason about shapes, and three stars for a multi-step task.

## 5. Complete exercise list

The following tables keep the lesson-to-exam source trail for maintainers. For the full task wording and examples, use the linked notebooks. For the exact reference code, rules, and seeded cases, see the exercise catalog.

### [01. Arrays and shapes](notebooks/01_arrays_and_shapes.ipynb)

| Exercise | Topic and source |
|---|---|

| 1.1 ★ | Read an array’s shape and data type |
| 1.2 ★ | Make five useful arrays |
| 1.3 ★ | Generate the same random numbers again (2026 Sample P4.1) |
| 1.4 ★★ | Show the same values as a vector, a column, and a row |
| 1.5 ★ | Pick out a row, a column, and a block |
| 1.6 ★★ | Replace values above a threshold |
| 1.7 ★★ | Split shuffled indices into training and test sets (2025 R1 P3.8 / 2026 Sample P9.14) |
| 1.8 ★ | Reshape and flatten six values |
| 1.9 ★★ | Follow an array through four shape changes (2026 Sample P4.2–4.4) |
| 1.10 ★★ | Compare reshaping with transposing |
| 1.11 ★★ | Move the color channels to the front |
| 1.12 ★★ | Join two arrays in three ways |
| 1.13 ★★ | Add a column of ones (2025 R1 P3.9) |
| 1.14 ★★ | Stack copies of a matrix vertically (2025 R2 P2.10) |
| 1.15 ★★★ | Build space-time points for a physics-informed neural network (2025 R2 P1.6–1.7, P1.12) |

### [02. Elementwise operations and broadcasting](notebooks/02_elementwise_and_broadcasting.ipynb)

| Exercise | Topic and source |
|---|---|

| 2.1 ★ | Apply three activation functions to every entry (2025 R1 P2.10, P3.16) |
| 2.2 ★★ | Turn scores into probabilities with stable softmax |
| 2.3 ★★ | Decide whether two shapes can broadcast |
| 2.4 ★★ | Build a table for all pairs (2026 Sample P5.5) |
| 2.5 ★★ | Sum down columns and across rows |
| 2.6 ★★ | Scale each column to the 0–1 range (2026 Sample P9.8) |
| 2.7 ★★ | Give every column mean 0 and standard deviation 1 |
| 2.8 ★★ | Scale every row to length 1 (2026 R1 P5.4) |
| 2.9 ★★ | Turn probabilities into labels and measure accuracy (2025 R1 P3.17) |
| 2.10 ★★ | Count values and filter rows in pandas (2026 Sample P9.7, P9.11) |
| 2.11 ★★★ | Give each category its own column (2026 Sample P9.9) |
| 2.12 ★★★ | Apply a linear layer with broadcasting (2025 R1 P2.3) |

### [03. Dot product, matmul, transpose](notebooks/03_dot_matmul_transpose.ipynb)

| Exercise | Topic and source |
|---|---|

| 3.1 ★ | Compute a dot product three ways |
| 3.2 ★★ | Compare the directions of two vectors |
| 3.3 ★★ | Multiply a matrix by a vector and add a bias (2025 R1 P2.1) |
| 3.4 ★★ | Predict the shape of a matrix product |
| 3.5 ★★ | Compare matrix multiplication with elementwise multiplication |
| 3.6 ★★ | Compare features with features and samples with samples |
| 3.7 ★★ | Scale each row and add the rows together |
| 3.8 ★★★ | Find the gradient of mean squared error without matrix multiplication (2026 R1 P4.2) |
| 3.9 ★★★ | Build a table of pairwise dot products without matrix multiplication (2026 R1 P5.6–5.8) |
| 3.10 ★★ | Compute attention scores for a batch |
| 3.11 ★★ | Build a matrix that rearranges entries (2026 Sample P2) |
| 3.12 ★★ | Add outer products to build a matrix (2026 R1 P3.2) |
| 3.13 ★★ | Read, build, and replace diagonals |

### [04. Linear-algebra toolbox](notebooks/04_linear_algebra_toolbox.ipynb)

| Exercise | Topic and source |
|---|---|

| 4.1 ★★ | Unit vectors, projections, and what’s left over (2026 Sample P1) |
| 4.2 ★★ | Find the boundary halfway between two points (2026 Sample P7.3) |
| 4.3 ★★ | Solve a system without finding the inverse (2024 IAIO Q6.3) |
| 4.4 ★★ | Find the eigenvalues of a 2×2 matrix (2025 R1 P1.5) |
| 4.5 ★★★ | Use matrix powers to compute Fibonacci numbers (2025 R1 P1.6–1.9) |
| 4.6 ★★ | Take a symmetric matrix apart and put it back together |
| 4.7 ★★ | Get the right shapes from SVD (2026 R1 P5.11) |
| 4.8 ★★★ | Use the SVD of W to understand W @ W.T (2026 R1 P5.12–5.13) |
| 4.9 ★★★ | Keep the strongest directions and measure the error (2026 R1 P5.14–5.15) |
| 4.10 ★★★ | Factor repeated weights for an attention model (2025 R2 P2.10) |
| 4.11 ★★ | Use rank to understand a polynomial kernel (2026 Sample P5.3–5.4) |
| 4.12 ★★★ | Measure distances two ways, then run one k-means step (2024 IAIO Q3, 2026 R1 P9) |

### [05. Where it shows up in AI (NumPy first, then the PyTorch twin)](notebooks/05_where_it_shows_up_in_ai.ipynb)

| Exercise | Topic and source |
|---|---|

| 5.1 ★★★ | Build a linear layer in NumPy (2025 R1 P2.3–2.4) |
| 5.2 ★★ | Count a model’s trainable numbers (2025 R1 P2.6, 2024 IAIO Q4, 2026 Sample P12.3) |
| 5.3 ★★ | Reuse the same weights in two directions (2025 R1 P2.7–2.9) |
| 5.4 ★★★ | Fit a line with gradient descent |
| 5.5 ★★★ | Train a logistic regression classifier two ways (2025 R1 P3.16–3.18) |
| 5.6 ★★★ | Build multi-head attention in NumPy (2025 R2 P2.5) |
| 5.7 ★★★ | Share keys and values across query heads (2025 R2 P2.7) |
| 5.8 ★★★ | Find each token’s closest other token (2026 R1 P5.9) |
| 5.9 ★★★ | Compress a table of word vectors (2026 R1 P5, condensed) |
| 5.10 ★★ | Turn RGB images into a batch (2025 R2 P3.4) |
| 5.11 ★★ | Classify points using the three sides of a triangle (2026 Sample P11 / 2026 R1 P7.4) |
| 5.12 ★★ | Change how sharply softmax favors the largest score (2025 R2 P3.20) |
| 5.13 ★★★ | Measure how well images and captions match (2025 R2 P3.15) |

### [07. PyTorch bridge (optional but recommended before Round 2)](notebooks/07_pytorch_bridge.ipynb)

| Exercise | Topic and source |
|---|---|

| 7.1 ★★★ | Repeat familiar NumPy tasks in PyTorch |
| 7.2 ★★★ | Build a ReLU, a threshold unit, and a linear layer (2025 R1 P2.10, 2026 R1 P7.1–7.3) |
| 7.3 ★★★ | Train a small network to fit a noisy sine wave (2025 R1 P2.11–2.13) |
| 7.4 ★★★ | Compute first, second, and third derivatives (2025 R2 P1.9) |
| 7.5 ★★★ | Turn multi-head attention into a PyTorch module (2025 R2 P2.5) |
| 7.6 ★★★ | Batch sequences of different lengths (2025 R2 P1.4–1.5, P3.8–3.9) |


### 06. Mock exams

Both exams allow 60 minutes and are worth 100 points. The code score awards a problem’s points only if all its checked parts pass.

| Problem | Mock A (NumPy) | Points | Mock B (NumPy and PyTorch) | Points |
|---|---|---:|---|---:|
| 1 | Track four shape transformations | 10 | Use matrix powers to compute Fibonacci terms | 20 |
| 2 | Build a table for every pair of entries | 10 | Build a NumPy linear layer | 15 |
| 3 | Find the boundary between two points | 10 | Define two PyTorch modules | 15 |
| 4 | Find an error gradient without matrix multiplication | 15 | Prepare a dataset and fit logistic regression | 30 |
| 5 | Analyze and compress word vectors | 45 | Build and compare two attention modules | 20 |
| 6 | Build a matrix from outer products | 10 | — | — |

## 6. Practice data

The included data generators produce clustered word vectors, small classification datasets, and a table for k-means. The Titanic-style example has the same kinds of columns as the exam task, but the labels are random. None of the notebooks relies on downloading the original datasets. Related exam materials include Titanic, GloVe, and the USAAIO sample bank and breast-cancer datasets.

## 7. Writing lessons for beginners

Introduce one idea at a time. Explain what an operation does before naming its NumPy or PyTorch function. Use small numbers students can check by hand. State what each axis means, ask students to predict shapes before running code, and put the hints behind a fold.

The first hint should help students get started. The second should help them check a shape, value, or property without needing to see the answer. End each chapter with a short list of skills students can try again on their own.

## 8. Checks before publishing

1. Run `python -m pytest -q` to check answers, notebook structure, and rule enforcement.
2. Run `python -m scripts.run_all --folder both` to check that student notebooks run even with blank answers and that every instructor answer passes.
3. Keep imports in Setup, keep generated datasets small, and leave execution outputs out of the committed notebooks.
4. Check that task wording, source labels, and rules still match the exercise catalog. Keep example timings separate from claims about Colab speed.
