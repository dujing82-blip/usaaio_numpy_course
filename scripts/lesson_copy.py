"""Plain-English text shared by the lesson and instructor notebooks."""
from pathlib import Path


def load_exercise_copy():
    path = Path(__file__).with_name('lesson_exercises.txt')
    copy = {}
    for block in path.read_text(encoding='utf-8').split('\n@')[1:]:
        header, *fields = block.strip().splitlines()
        exercise_id, title = header.split(' ', 1)
        if exercise_id in copy or len(fields) not in (4, 5):
            raise ValueError(f'Check the lesson text for {exercise_id}')
        task, shapes, hint, check, *why = fields
        copy[exercise_id] = (title, task.replace(r'\n', '\n'), shapes, hint, check, *why)
    for exercise_id, source in {'A.1': '1.9', 'A.2': '2.4', 'A.6': '3.12', 'B.2': '5.1'}.items():
        copy[exercise_id] = copy[source]
    return copy


INTRO = {
    '1': '''A NumPy array stores values in a grid. Its **shape** tells you the length of each axis. For a `(2, 3)` array, axis `0` counts the two rows and axis `1` counts the three columns. `ndim` is the number of axes, `size` is the total number of entries, and `dtype` tells you how each value is stored.

Python starts counting at `0`. A slice `a:b` includes `a` but stops just before `b`.

| Code | What it does | Result shape for `X` of shape `(2, 3)` |
|---|---|---|
| `X[0]` | Picks the first row | `(3,)` |
| `X[:, 0]` | Picks the first column as a flat array | `(2,)` |
| `X[:, :1]` | Picks the first column and keeps the column axis | `(2, 1)` |
| `X.reshape(3, 2)` | Groups the same values into three rows of two | `(3, 2)` |
| `X.T` | Turns rows into columns | `(3, 2)` |

The last two examples have the same shape, but they can put the values in different places. Try them with `np.arange(6).reshape(2, 3)` to see the difference.''',
    '2': '''**Elementwise** means working one entry at a time. If two arrays have the same shape, `A * B` multiplies entries in the same positions. **Broadcasting** lets different shapes work together. For example, adding a vector of length 3 to a `(2, 3)` grid adds that vector to each row without making two copies.

Compare shapes from right to left. Two dimensions match when they are equal or one is 1. Treat any missing leading dimension as 1.

| Shapes | Result | Why |
|---|---|---|
| `(2, 3)` and `(3,)` | `(2, 3)` | The same three values apply to both rows. |
| `(2, 3)` and `(2, 1)` | `(2, 3)` | Each row gets its own value across all columns. |
| `(2, 3)` and `(2,)` | Not compatible | The last sizes, 3 and 2, do not match. |
| `(4, 1)` and `(1, 3)` | `(4, 3)` | The column and row meet at every pair of positions. |

A **reduction** combines values along an axis. `sum(axis=1)` adds across the columns and gives one result per row. Use `keepdims=True` to keep the reduced axis at length 1 when you still need it for broadcasting.''',
    '3': '''A **dot product** multiplies matching entries and adds the products. For `[1, 2]` and `[3, 4]`, that is `1*3 + 2*4 = 11`.

Matrix multiplication repeats this calculation for every row of the first matrix and every column of the second. In `(M, N) @ (N, P)`, the inner sizes must match. You add over those `N` entries and keep a result of shape `(M, P)`. In contrast, `*` multiplies entry by entry and does not add the products.

If each row of `X` is one sample, `X @ theta` makes one prediction per sample. `X.T @ r` goes the other way: it weights the sample rows by `r` and adds them, leaving one result per feature. Later, you’ll reproduce both calculations with broadcasting and a sum.''',
    '4': '''A vector is a list of numbers. You can picture it as an arrow. A matrix can change that arrow by stretching it, turning it, or projecting it onto a line. In this notebook, you’ll use NumPy to answer three questions about those changes.

- **What input produced this output?** `np.linalg.solve(A, b)` finds `x` in `A @ x = b`.
- **Which directions does a symmetric matrix scale without turning them onto a different line?** `np.linalg.eigh` finds those directions (the eigenvectors) and their scale factors (the eigenvalues).
- **What are the strongest directions in a rectangular matrix?** Singular value decomposition (SVD) describes the matrix using directions and nonnegative numbers called singular values. Keeping only the largest ones gives a smaller approximation.

In NumPy’s reduced SVD, the outputs are `U`, `s`, and `Vt`. The last one is `V` transposed. To rebuild the original matrix `W`, use `(U * s) @ Vt`. Later, you’ll see why squaring `s` gives the eigenvalues for the reduced decomposition of `W @ W.T`.

A **shape** tells you the size of an array along each axis. For example, `(3, 2)` means three rows and two columns, `(3,)` means a one-dimensional array with three entries, and a **scalar** is just one number.''',
    '5': '''In this notebook, you’ll use the same array operations to build parts of real AI models. A **linear layer** combines input features to make new ones. **Gradient descent** updates the model’s weights in small steps to reduce its error. **Attention** compares queries with keys, turns those scores into probabilities, and uses the probabilities to mix value vectors. You’ll also prepare a batch of images and compare word vectors.

For each operation, write down what its axes mean. In an image batch of shape `(B, C, H, W)`, for example, they stand for batch, color channel, height, and width. The examples are small and use generated practice data, so you can run everything on a CPU.''',
    '7': '''A PyTorch **tensor** is like a NumPy array. PyTorch can also keep track of the operations used to compute a tensor so it can work out derivatives for you. If a floating-point tensor has `requires_grad=True`, PyTorch can track operations involving it. Use `backward()` or `torch.autograd.grad()` to calculate derivatives.

Use `detach()` to get a tensor that is no longer attached to the tracked calculation, or `item()` to read a one-entry tensor as a Python number. Use `torch.no_grad()` when you do not need derivative tracking, such as when copying trained weights for a test.

| In NumPy | In PyTorch |
|---|---|
| `axis`, `keepdims` | `dim`, `keepdim` |
| `expand_dims` | `unsqueeze` |
| Transpose with a list of axes | `permute` |
| `concatenate` | `cat` |
| `ndarray` | `Tensor` |

These exercises run on a CPU. `torch.from_numpy` can share memory with the NumPy array, so an edit can affect both. `torch.tensor` makes a copy.''',
}

TAKEAWAYS = {
    '1': ('Read an array’s shape, number of axes, size, and data type.', 'Select rows, columns, and blocks without a loop.', 'Explain the difference between reshaping, transposing, stacking, and joining.'),
    '2': ('Check whether two shapes can broadcast.', 'Choose an axis for summing or normalizing.', 'Use a Boolean mask to select or count entries.'),
    '3': ('Predict the shape of a matrix product.', 'Explain the difference between `*` and `@`.', 'Use broadcasting and sums for dot products, similarities, and gradients.'),
    '4': ('Find a projection and explain what the residual tells you.', 'Use eigenvalues and eigenvectors to rebuild a symmetric matrix or compute its powers.', 'Read the outputs of SVD and use them to approximate a matrix.'),
    '5': ('Track the features and batch axes through a linear layer.', 'Explain how gradient descent updates a model.', 'Explain how attention turns scores into a weighted mix of values.'),
    '7': ('Translate common NumPy operations into PyTorch.', 'Use automatic differentiation and train a small model.', 'Batch sequences of different lengths with a padding mask.'),
    'A': ('Review any task where I used a restricted operation.', 'Check my written reasoning about rank and cosine similarity.'),
    'B': ('Review any task where I used a restricted operation.', 'Check that I fit preprocessing on the training split only and compared attention modules with identical weights.'),
}

# Match function order in the reference code. Mock problems reuse the same text
# when their function signatures and tasks match a regular exercise.
DOCSTRINGS = {
    '1.1': ('Return the shape, number of axes, number of entries, and dtype name.',),
    '1.2': ('Return zeros, ones, an identity matrix, and two evenly spaced ranges.',),
    '1.3': ('Return a standard normal array with the requested shape and seed.',),
    '1.4': ('Return the same three values as a flat array, column, and row.',),
    '1.5': ('Return the second row, third column, specified block, and last column.',),
    '1.6': ('Replace values above t in a copy of arr.',),
    '1.7': ('Return the training indices first and the test indices second.',),
    '1.8': ('Return a two-row grid, a column, and a flat copy.',),
    '1.9': ('Return the shapes after removing, inserting, swapping, and flattening axes.',),
    '1.10': ('Return the reshaped matrix first and its transpose second.',),
    '1.11': ('Move the color channel axis of an HWC image to the front.',),
    '1.12': ('Return two vectors joined end to end, as rows, and as columns.',),
    '1.13': ('Add a column of ones on the right of X.',),
    '1.14': ('Stack k copies of the whole matrix vertically.',),
    '1.15': ('Return the starting-time points as (time, position) rows.', 'Return points at both ends of the interval as (time, position) rows.', 'Return all time-position pairs, grouped by time.'),
    '2.1': ('Apply sigmoid to each entry.', 'Keep positive entries and replace negative ones with zero.', 'Apply the hyperbolic tangent to each entry.'),
    '2.2': ('Turn scores along the last axis into probabilities that sum to 1.',),
    '2.3': ('Return the broadcast shape, or None when the shapes do not match.',),
    '2.4': ('Return the polynomial kernel value for each pair of entries in x.',),
    '2.5': ('Return column sums, row sums, and row sums with a column axis.',),
    '2.6': ('Scale each column to the range from 0 to 1.',),
    '2.7': ('Give each column mean 0 and population standard deviation 1.',),
    '2.8': ('Scale each nonzero row to length 1.',),
    '2.9': ('Label probabilities of 0.5 or higher as 1 and the rest as 0.', 'Return the fraction of predictions that match the labels.'),
    '2.10': ('Count the string unknown in each column.', 'Count y values for rows with married status and an odd age.'),
    '2.11': ('Make one row per label with a 1 in its category column.',),
    '2.12': ('Apply weights and bias to the last axis using broadcasting and a sum.',),
    '3.1': ('Return the same dot product computed in three ways.',),
    '3.2': ('Return the cosine similarity of two nonzero vectors.',),
    '3.3': ('Multiply W by x and add one bias per output.',),
    '3.4': ('Return the shape of a matrix product, or None if it cannot be formed.',),
    '3.5': ('Return the matrix product followed by the elementwise product.',),
    '3.6': ('Return the feature Gram matrix followed by the sample Gram matrix.',),
    '3.7': ('Return a weighted sum of the rows using matrix multiplication.', 'Return a weighted sum of the rows using broadcasting and a sum.'),
    '3.8': ('Return the mean squared error gradient with respect to theta.',),
    '3.9': ('Return a table of dot products between all pairs of rows.',),
    '3.10': ('Return one scaled query-key score table per batch item and head.',),
    '3.11': ('Build a matrix that rearranges vector entries into the given order.',),
    '3.12': ('Return the sum of the outer products of corresponding vectors.',),
    '3.13': ('Build a diagonal matrix, read a diagonal, and return a trace.', 'Return a copy with negative infinity on the diagonal.'),
    '4.1': ('Return the unit direction, signed coefficient, projection, and residual.',),
    '4.2': ('Return the unit normal and offset of the boundary between two points.',),
    '4.3': ('Solve A @ x = b and return x as a one-dimensional array.',),
    '4.4': ('Return the two real eigenvalues of [[a, b], [c, d]], larger first.',),
    '4.5': ('Store the eigenvectors and eigenvalues of the Fibonacci step matrix.', 'Return the requested terms as an int32 array.', 'Plot the requested terms with a red dashed line and x markers.'),
    '4.6': ('Return the eigenvalues and matching eigenvectors of a symmetric matrix.',),
    '4.7': ('Return the reduced SVD as U, s, and V, with V untransposed.',),
    '4.8': ('Return Q and lam so they reconstruct W @ W.T.', 'Return the sum of squares of the entries of W @ W.T.'),
    '4.9': ('Return the relative squared error after keeping r singular directions.', 'Return one relative squared error per rank, from 1 through d.'),
    '4.10': ('Return the right factor first and the left factor second.',),
    '4.11': ('Return the rank of the degree-4 polynomial kernel matrix for x.',),
    '4.12': ('Return squared distance tables from the dot-product and broadcasting methods.', 'Return the index of the nearest center for every point in X.', 'Return the mean of the points assigned to each cluster, in label order.'),
    '5.1': ('Store the layer sizes and initialize the weight and bias.', 'Apply the linear layer to the last axis of x.'),
    '5.2': ('Count the weights and any biases in a linear layer.', 'Count the weights and biases between neighboring layer widths.', 'Count the weights and any biases in a 2D convolution.', 'Count two bias-free linear layers that go from d to f and back.'),
    '5.3': ('Apply W and then its transpose to each input vector.',),
    '5.4': ('Fit a weight vector and return the loss after each update.',),
    '5.5': ('Map each entry to a probability using sigmoid.', 'Choose a solver and store its settings.', 'Fit the coefficients using the selected solver and return this model.', 'Return a 0 or 1 label for each row of X.', 'Return the fraction of labels predicted correctly.'),
    '5.6': ('Return the multi-head attention output for the query sequence.',),
    '5.7': ('Return attention output using shared key and value heads.',),
    '5.8': ('Map each token to its most similar other token.',),
    '5.9': ('Return the normalized rows, similarities, decompositions, norm, and error curve.',),
    '5.10': ('Stack channel-first images with pixel values scaled to [-1, 1].',),
    '5.11': ('Return 1 for points inside or on the triangle and 0 otherwise.',),
    '5.12': ('Scale the scores by temperature and apply softmax on the last axis.',),
    '5.13': ('Return the average image-to-text and text-to-image matching loss.',),
    '7.1': ('Return a grid, column, and flat tensor.', 'Return a tuple of shapes after four successive changes.', 'Join two tensors end to end, as rows, and as columns.', 'Scale each nonzero row to length 1.', 'Return the table of dot products between rows.', 'Move the color channel axis to the front.'),
    '7.2': ('Replace negative values with zero.', 'Return floating-point 1 at or above zero, and 0 below zero.', 'Initialize the trainable weights and optional bias.', 'Apply the layer to the last axis of x.'),
    '7.3': ('Build a one-input, one-output network with 32 hidden units.', 'Run x through the layer stack.', 'Train on the full batch and return the model and loss history.'),
    '7.4': ('Return the six requested partial derivatives as Python numbers.', 'Return the first and second derivatives of each squared entry.'),
    '7.5': ('Register trainable query, key, value, and output weights.', 'Attend from queries in x to keys and values from y.'),
    '7.6': ('Store the original token sequences.', 'Return the number of sequences.', 'Return one sequence as an int64 tensor.', 'Pad the batch and return token IDs and a mask.'),
    'A.5': ('Convert the input vectors to a floating-point array.', 'Scale each row to length 1.', 'Return the theoretical lower and upper similarity bounds.', 'Return the table of dot products between rows.', 'Return the diagonal of the similarity table.', 'Find each token’s most similar other token.', 'Return the reduced SVD as U, s, and V.', 'Return the eigenvectors and eigenvalues for W @ W.T.', 'Return the sum of squares of the entries of W @ W.T.', 'Return the factor built from the first r singular directions.', 'Return the relative squared error for every rank.'),
    'B.3': ('Replace negative entries with zero.', 'Build the three-part sequential model.', 'Run x through the layer stack.'),
}
DOCSTRINGS['B.4'] = DOCSTRINGS['5.5'] + ('Prepare train and test features and labels without fitting on test rows.',)
DOCSTRINGS['B.5'] = DOCSTRINGS['7.5'] + ('Register query weights and shared key and value weights.', 'Compute attention by broadcasting the shared heads.')

RULES = {
    'no_loops': 'do not use loops or comprehensions',
    'no_linalg': 'do not use `np.linalg`',
    'no_matmul': 'do not use `@` or matrix-product functions such as `dot`, `matmul`, or `einsum`',
    'no_transpose': 'do not transpose or reorder axes with `.T`, `transpose`, `swapaxes`, or similar operations',
    'no_numpy': 'use plain Python, without NumPy',
    'no_kv_copies': 'broadcast keys and values without copying them',
    'final_dict_only': 'use no loops except the one dictionary comprehension in the final return',
    'require_seed_reset': 'reset the random generator with `np.random.seed()` after the shuffle',
}

# These short reminders are shown before students write code, without giving
# away the answer when predicting shapes is itself the task.
PREDICTIONS = {
    '1.1': 'For a grid with two rows and three columns, what are its shape, number of axes, and total size?',
    '1.9': 'Write the four shapes you expect for an input of shape `(5, 8, 3, 1, 2)`.',
    '1.10': 'Sketch both output grids and mark the positions where their values differ.',
    '1.15': 'Why does a 101-by-101 grid of coordinate pairs become an array of shape `(10201, 2)`?',
    '2.2': 'What shape should the denominator have so each set of scores divides by its own sum?',
    '2.8': 'What is the shape of the row lengths with and without `keepdims=True`?',
    '3.8': 'The residual has shape `(N,)`. What shape should it have to multiply every feature of its own sample?',
    '5.6': 'Write the shape of the score array and identify the axis that softmax should normalize.',
    'A.1': 'Write the four shapes you expect for an input of shape `(5, 8, 3, 1, 2)`.',
    'A.5': 'Write the shape of the similarity matrix and the rank-r factor, then give your written explanation of rank and cosine similarity here.',
}
