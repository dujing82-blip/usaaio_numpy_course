# USAAIO NumPy & PyTorch Practice

[![Notebook checks](https://github.com/dujing82-blip/usaaio_numpy_course/actions/workflows/ci.yml/badge.svg)](https://github.com/dujing82-blip/usaaio_numpy_course/actions/workflows/ci.yml)
![CPU only](https://img.shields.io/badge/runtime-CPU-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Learn NumPy and PyTorch by writing short programs and checking your own work.**

Start with arrays and shapes, then use the same ideas to build pieces of AI models. The course has **71 practice exercises** and **11 problems across two mock exams**. You do not need prior NumPy experience.

## Start here

1. Open **00. Set Up Colab** from the table below and use a CPU runtime.
2. Choose **File → Save a copy in Drive** to keep your work.
3. Run **Setup**. Read each task and write down the shapes you expect before you code.
4. Add your answer only where you see `YOUR CODE HERE`. Run the answer cell, then its grader. A blank answer shows `FAIL`. Open a hint if you get stuck and try again.
5. Move on when each exercise shows `ALL PASS` and you can explain why the shapes work.

Setup needs internet access to install the course’s grading tools. The exercises generate their own practice data. You do not need a GPU or a separate dataset download.

| Notebook | What you practice | Open |
|---|---|---|
| 00. Set Up Colab | Run your first cell and learn how the grader works | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dujing82-blip/usaaio_numpy_course/blob/main/notebooks/00_setup_and_how_to_use.ipynb) |
| 01. Arrays and Shapes | Create, slice, reshape, and join arrays | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dujing82-blip/usaaio_numpy_course/blob/main/notebooks/01_arrays_and_shapes.ipynb) |
| 02. Elementwise Operations and Broadcasting | Work entry by entry, combine values along an axis, and make different shapes fit | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dujing82-blip/usaaio_numpy_course/blob/main/notebooks/02_elementwise_and_broadcasting.ipynb) |
| 03. Dot Products, Matrix Multiplication, and Transpose | Multiply vectors and matrices, and keep track of which axes stay | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dujing82-blip/usaaio_numpy_course/blob/main/notebooks/03_dot_matmul_transpose.ipynb) |
| 04. Linear Algebra Toolbox | Project vectors, solve equations, and take matrices apart with eigenvalues and SVD | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dujing82-blip/usaaio_numpy_course/blob/main/notebooks/04_linear_algebra_toolbox.ipynb) |
| 05. How AI Models Use Array Operations | Build linear layers and attention, compare word vectors, and batch images | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dujing82-blip/usaaio_numpy_course/blob/main/notebooks/05_where_it_shows_up_in_ai.ipynb) |
| 07. From NumPy to PyTorch | Optional lessons on tensors, automatic differentiation, and data loaders | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dujing82-blip/usaaio_numpy_course/blob/main/notebooks/07_pytorch_bridge.ipynb) |
| 06A. Mock Exam A | 60 minutes of NumPy practice | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dujing82-blip/usaaio_numpy_course/blob/main/notebooks/06_mock_exam_A.ipynb) |
| 06B. Mock Exam B | 60 minutes of NumPy and PyTorch practice | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dujing82-blip/usaaio_numpy_course/blob/main/notebooks/06_mock_exam_B.ipynb) |

## A four-week route through the course

| Week | What to do |
|---|---|
| 1 | Work through 01 and 02. Focus on shapes, indexing, and broadcasting. |
| 2 | Work through 03 and 04. Practice multiplication and linear algebra. |
| 3 | Try the AI examples in 05. Add 07 if you want to practice PyTorch. |
| 4 | Take both 60-minute mock exams, then review your mistakes. |

Try three to five exercises per session. One star (`★`) means one main operation. Two (`★★`) mean you’ll need to think about shapes. Three (`★★★`) mean you’ll combine several steps.

## How the practice problems were made

The course draws on the 2024 IAIO, the 2025 USA-NA-AIO, and 2026 USAAIO Round 1 materials. The source labels follow the course’s exam map and have not been checked independently against every original problem. The mock exams use new practice data and are not official papers. The course is independent of the contest organizers. To find the original papers, see [USAAIO Past Problems](https://www.usaaio.org/past-problems).

A few details are worth watching as you work.

- At `(p, q) = (1, 2)`, the second derivative of `p² + q³ + p*q²` with respect to `q` is `14`, not `12`.
- Round Fibonacci results before converting them to `int32`. A value like `8.999999` should become `9`, not `8`.
- Eigenvectors can point in either of two opposite directions. Where the task allows it, the grader checks whether the factors rebuild the matrix and have the right shapes and orthogonality rather than requiring an exact sign.
- A low-rank **squared** error for `W @ W.T` uses fourth powers of the singular values of `W`. The corresponding error for `W` itself uses squares.
- For scaling and normalization, follow the assumptions in each exercise. For example, dividing by a row’s length requires a nonzero row.
- The practice Titanic labels are random. The task checks that you prepare the data and fit the model correctly, not that you get high accuracy. Fit `StandardScaler` using only the training split.
- In the CLIP exercise, `log_tau` is the log of the temperature. Divide the scores by `exp(log_tau)`.
- In the space-time grid exercises, each row is `(t, x)`. Use `meshgrid(indexing="ij")` for the full grid and list the `x = 0` boundary rows before the `x = 1` rows.

The grader checks your code and flags common rule violations. It is not a secure exam system. Check your own shape predictions, written reasoning, import choices, and plot styling. The answer cells in the student notebooks are blank. The repository also includes instructor references for review after practice.

## Topic map

A label such as `[B2]` tells you which skill an exercise practices. Find the label below for the tools to use and where related problems appeared. `R1` and `R2` mean Round 1 and Round 2. `P` means problem and `Q` means question.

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

### F. Rules for exam-style questions

1. Use only the imports provided in Setup.
2. If a task bans loops, that includes `for`, `while`, and comprehensions. If a task allows one training loop, use it only for the training steps.
3. When a task bans a library or operation, follow that task’s full list of restrictions.
4. Return the stated shape and data type. For example, an answer may need one `int32` value per index.
5. Use the requested random seed and reset it when the task asks you to.
6. Print only what the task asks for, with four decimal places when specified.

---


## Quick reference

| What you want to do | Example code |
|---|---|
| Scale each row to length 1 without `np.linalg` | `W = V / np.sqrt(np.sum(V**2, axis=1, keepdims=True))` |
| Multiply every pair of entries in a vector | `P = x[:, None] * x[None, :]` |
| Find dot products between rows | `S = W @ W.T`  or  `np.sum(W[:, None, :] * W[None, :, :], axis=-1)` |
| `X @ theta` without `@` | `np.sum(X * theta, axis=1)` |
| `X.T @ r` without `@` or `.T` | `np.sum(r[:, None] * X, axis=0)` |
| Add a column of ones for a bias | `np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)` |
| Shuffle indices and split into test and train | `idx = np.random.permutation(N); test, train = idx[:k], idx[k:]` |
| softmax | `e = np.exp(z - z.max(-1, keepdims=True)); e / e.sum(-1, keepdims=True)` |
| Measure accuracy or turn probabilities into labels | `np.mean(pred == y)` · `np.where(p >= 0.5, 1, 0)` |
| Find the most similar other row | `np.fill_diagonal(S, -np.inf); np.argmax(S, axis=1)` |
| Build the leading `r` columns scaled by singular values | `U, s, Vt = np.linalg.svd(W, full_matrices=False); W_r = U[:, :r] * s[:r]` |
| Raise a symmetric matrix to power `n` | `lam, Q = np.linalg.eigh(A); A_n = Q @ np.diag(lam**n) @ Q.T` |
| Split and merge attention heads in PyTorch | `x.reshape(B, L, H, d).permute(0, 2, 1, 3)` · reverse the two steps to merge |
| Move image channels to the front | `np.transpose(img, (2, 0, 1))` / `t.permute(2, 0, 1)` |

---


## Local development

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
python -m pytest -q
python -m scripts.run_all --folder both
```

The first five commands install the tools and run the tests. The final command runs all student and instructor notebooks using the local copy of the grading package. It skips Colab’s installation cell. All instructor exercises must pass, and student notebooks must run without crashing even when the answer cells are blank. GitHub Actions runs the same checks.

Edit the exercise explanations in `scripts/lesson_exercises.txt` and the shared notebook wording in `scripts/lesson_copy.py`. Run `python -m scripts.build_notebooks` to update both sets of notebooks and `exercise_manifest.json`, which lists the checks and rules for every exercise. To rebuild only the student stubs from existing instructor notebooks, use `python -m scripts.strip_solutions`.

If your machine cannot start separate Jupyter kernels, run `python -m scripts.run_all --folder both --in-process`. For more on the checks, see the [validation report](VALIDATION.md).

The original course code uses the MIT license. Exam names and source materials belong to their respective owners.
