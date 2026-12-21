"""
Shared Triton implementations of indexed/scatter matrix operations from
cudamatrix.

Corresponds to kernels in src/cudamatrix/cu-kernels.cu A7:
  _matrix_lookup, _cuda_comp_obj_deriv, _cuda_matrix_add_elements,
  _cuda_matrix_add_indexed_values, _cuda_matrix_add_to_elements,
  _cuda_vector_copy_elements, _sy_add_tr2

Struct flattening (AOT C interfaces cannot pass struct pointers):
  Int32Pair* → const int32_t* indices_data  (stride-2: [first0, second0, first1, ...])
  MatrixElement<float>* → const int32_t* x_data  (stride-3: [row, col, weight_bits, ...])
    where weight_bits is the float32 weight reinterpreted as int32 bits.
    In the Triton kernel, weight is recovered via tl.cast(w_bits, tl.float32, bitcast=True).

Grid strategy (all kernels):
  1D grid, one program per output element.
  No BLOCK_SIZE constexpr needed -- each program handles one index/element.

f32-only: Dispatch covers only the float path; double path keeps original CUDA.
"""

import torch
import triton.language as tl

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_" + Path(__file__).stem, _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


def _as_tensor(x):
    tensor_fn = getattr(x, "tensor", None)
    if callable(tensor_fn):
        return tensor_fn()
    return x


def _matrix_view(tensor, rows: int, cols: int, stride: int):
    tensor = _as_tensor(tensor)
    if tensor.dim() >= 2:
        return tensor[: int(rows), : int(cols)]
    return tensor.reshape(int(rows), int(stride))[:, : int(cols)]


def _matrix_storage_1d(tensor, rows: int, stride: int):
    tensor = _as_tensor(tensor)
    needed = int(rows) * int(stride)
    if tensor.dim() == 1:
        flat = tensor.reshape(-1)
        if flat.numel() < needed:
            raise ValueError("tensor storage is smaller than requested matrix ABI")
        return flat[:needed]
    available = tensor.untyped_storage().nbytes() // tensor.element_size() - tensor.storage_offset()
    if available < needed:
        raise ValueError("tensor storage is smaller than requested matrix ABI")
    return torch.as_strided(
        tensor,
        (needed,),
        (1,),
        storage_offset=tensor.storage_offset(),
    )


def _prepare_matrix_storage(tensor, rows: int, cols: int, stride: int):
    tensor = _as_tensor(tensor)
    if tensor.dim() == 1:
        flat = tensor.reshape(-1)
        needed = int(rows) * int(stride)
        if flat.numel() >= needed:
            return flat[:needed], None, None
        storage = torch.empty(needed, device=tensor.device, dtype=tensor.dtype)
        logical = flat[: int(rows) * int(cols)].view(int(rows), int(cols))
        view = torch.as_strided(storage, (int(rows), int(cols)), (int(stride), 1))
        view.copy_(logical)
        return storage, view, logical
    try:
        return _matrix_storage_1d(tensor, rows, stride), None, None
    except ValueError:
        storage = torch.empty(int(rows) * int(stride), device=tensor.device, dtype=tensor.dtype)
        view = torch.as_strided(storage, (int(rows), int(cols)), (int(stride), 1))
        logical = tensor[: int(rows), : int(cols)]
        view.copy_(logical)
        return storage, view, logical


def decode_index_pairs(indices_data, size: int):
    return _as_tensor(indices_data).reshape(-1)[: int(size) * 2].view(int(size), 2).long()


def decode_matrix_elements(x_data, count: int):
    triples = _as_tensor(x_data).reshape(-1)[: int(count) * 3].view(int(count), 3)
    rows = triples[:, 0].long()
    cols = triples[:, 1].long()
    weights = triples[:, 2].to(torch.int32).contiguous().view(torch.float32)
    return rows, cols, weights


# ---------------------------------------------------------------------------
# 1. matrix_lookup_kernel_f32
#    output[ind] = data[indices[ind].first * stride + indices[ind].second]
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride", "indices_size"])
def matrix_lookup_kernel_f32(
    data_ptr,       # const float* data          (input dense matrix)
    rows,           # int: mat.rows
    cols,           # int: mat.cols
    stride,         # int: mat row stride
    indices_data,   # const int32_t* indices_data [indices_size * 2]  (first, second interleaved)
    indices_size,   # int: number of index pairs
    output_ptr,     # float* output              [indices_size]
):
    """
    output[ind] = data[indices[ind].first * stride + indices[ind].second]

    Int32Pair flattened: indices_data[ind*2+0]=first, indices_data[ind*2+1]=second.

    Original: _matrix_lookup<float> (cu-kernels.cu:1536)
    Grid: (indices_size,)  one program per output index
    """
    ind = tl.program_id(0)
    mask = ind < indices_size

    first  = tl.load(indices_data + ind * 2 + 0, mask=mask, other=0)
    second = tl.load(indices_data + ind * 2 + 1, mask=mask, other=0)
    val    = tl.load(data_ptr + first * stride + second, mask=mask, other=0.0)
    tl.store(output_ptr + ind, val, mask=mask)


def matrix_lookup_triton(data, rows, cols, stride, indices_data, indices_size, output):
    """Python launcher for matrix_lookup_kernel_f32."""
    grid = (indices_size,)
    data_storage, _, _ = _prepare_matrix_storage(data, rows, cols, stride)
    matrix_lookup_kernel_f32[grid](
        data_storage, rows, cols, stride, indices_data, indices_size, output)


# ---------------------------------------------------------------------------
# 2. comp_obj_deriv_kernel_f32
#    For each element i: row=x[i].row, label=x[i].column, weight=x[i].weight
#      z2[row * d2.stride + label] += weight / z[row * d.stride + label]
#      t[0] += weight * log(z[row * d.stride + label])   (atomic)
#      t[1] += weight                                     (atomic)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["s", "z_rows", "z_cols", "z_stride", "z2_rows", "z2_cols", "z2_stride"])
def comp_obj_deriv_kernel_f32(
    x_data,         # const int32_t* x_data  [s * 3] (row, col, weight_bits interleaved)
    s,              # int: number of MatrixElement entries
    z_ptr,          # const float* z         (input probability matrix)
    z_rows,         # int: z.rows
    z_cols,         # int: z.cols
    z_stride,       # int: z row stride
    z2_ptr,         # float* z2              (gradient accumulation matrix)
    z2_rows,        # int: z2.rows
    z2_cols,        # int: z2.cols
    z2_stride,      # int: z2 row stride
    t_ptr,          # float* t               [2]: t[0]=tot_objf, t[1]=tot_weight
):
    """
    For each MatrixElement x[i]: row=x_data[i*3+0], label=x_data[i*3+1],
    weight=bitcast(x_data[i*3+2] as float32)
      z2[row * z2_stride + label] += weight / z[row * z_stride + label]
      t[0] += weight * log(z[row * z_stride + label])
      t[1] += weight

    Pre-condition: caller must zero t[0] and t[1] before this call.

    Original: _cuda_comp_obj_deriv<float> (cu-kernels.cu:1433)
    Grid: (s,)  one program per MatrixElement entry
    """
    i = tl.program_id(0)
    mask = i < s

    row_i = tl.load(x_data + i * 3 + 0, mask=mask, other=0)
    label_i = tl.load(x_data + i * 3 + 1, mask=mask, other=0)
    w_bits = tl.load(x_data + i * 3 + 2, mask=mask, other=0)
    weight = tl.cast(w_bits, tl.float32, bitcast=True)

    z_val = tl.load(z_ptr + row_i * z_stride + label_i, mask=mask, other=1.0)

    tl.atomic_add(z2_ptr + row_i * z2_stride + label_i,
                  weight / z_val, mask=mask)
    tl.atomic_add(t_ptr + 0,
                  weight * tl.log(z_val), mask=mask)
    tl.atomic_add(t_ptr + 1,
                  weight, mask=mask)


def comp_obj_deriv_triton(x_data, s, z, z_rows, z_cols, z_stride,
                           z2, z2_rows, z2_cols, z2_stride, t):
    """
    Python launcher for comp_obj_deriv_kernel_f32.
    x_data: int32 tensor with stride-3 layout [row0, col0, wbits0, row1, col1, wbits1, ...]

    Uses the shared stride-3 `x_data` ABI directly.
    """
    if s == 0:
        return
    t.zero_()

    grid = (s,)
    comp_obj_deriv_kernel_f32[grid](
        x_data, s, z, z_rows, z_cols, z_stride,
        z2, z2_rows, z2_cols, z2_stride, t)


# ---------------------------------------------------------------------------
# 3. matrix_add_elements_kernel_f32
#    data[x[i].row * stride + x[i].col] += alpha * x[i].weight
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride", "num_elements"])
def matrix_add_elements_kernel_f32(
    data_ptr,       # float* data              (in-out dense matrix)
    rows,           # int: data.rows
    cols,           # int: data.cols
    stride,         # int: data row stride
    alpha,          # float: scale factor
    x_data,         # const int32_t* x_data    [num_elements * 3] (row, col, weight_bits interleaved)
    num_elements,   # int: number of MatrixElement entries
):
    """
    data[x[i].row * stride + x[i].col] += alpha * x[i].weight

    Original: _cuda_matrix_add_elements<float> (cu-kernels.cu:1498)
    Grid: (num_elements,)  one program per MatrixElement entry
    """
    i = tl.program_id(0)
    mask = i < num_elements

    row_i = tl.load(x_data + i * 3 + 0, mask=mask, other=0)
    col_i = tl.load(x_data + i * 3 + 1, mask=mask, other=0)
    w_bits = tl.load(x_data + i * 3 + 2, mask=mask, other=0)
    weight = tl.cast(w_bits, tl.float32, bitcast=True)

    tl.atomic_add(data_ptr + row_i * stride + col_i,
                  alpha * weight, mask=mask)


def matrix_add_elements_triton(data, rows, cols, stride, alpha, x_data, num_elements):
    """
    Python launcher for matrix_add_elements_kernel_f32.
    x_data: int32 tensor with stride-3 layout [row0, col0, wbits0, row1, col1, wbits1, ...]

    Uses the shared stride-3 `x_data` ABI directly.
    """
    if num_elements == 0:
        return
    data_storage, data_view, data_logical = _prepare_matrix_storage(data, rows, cols, stride)

    grid = (num_elements,)
    matrix_add_elements_kernel_f32[grid](
        data_storage, rows, cols, stride, alpha, x_data, num_elements)
    if data_view is not None and data_logical is not None:
        data_logical.copy_(data_view)


# ---------------------------------------------------------------------------
# 4. matrix_add_indexed_values_kernel_f32
#    data[indices[i].first * stride + indices[i].second] += alpha * x[i]
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride", "s"])
def matrix_add_indexed_values_kernel_f32(
    rows,           # int: data.rows
    cols,           # int: data.cols
    stride,         # int: data row stride
    alpha,          # float: scale factor
    indices_data,   # const int32_t* indices_data [s * 2]  (first, second interleaved)
    x_ptr,          # const float* x             [s]
    s,              # int: number of entries
    data_ptr,       # float* data                (in-out dense matrix)
):
    """
    data[indices[i].first * stride + indices[i].second] += alpha * x[i]

    Int32Pair flattened same as K1.
    Uses atomic_add for potential write conflicts.

    Original: _cuda_matrix_add_indexed_values<float> (cu-kernels.cu:1509)
    Grid: (s,)  one program per entry
    """
    i = tl.program_id(0)
    mask = i < s

    first  = tl.load(indices_data + i * 2 + 0, mask=mask, other=0)
    second = tl.load(indices_data + i * 2 + 1, mask=mask, other=0)
    xi     = tl.load(x_ptr + i, mask=mask, other=0.0)

    tl.atomic_add(data_ptr + first * stride + second,
                  alpha * xi, mask=mask)


def matrix_add_indexed_values_triton(rows, cols, stride, alpha,
                                      indices_data, x, s, data):
    """Python launcher for matrix_add_indexed_values_kernel_f32."""
    if s == 0:
        return
    grid = (s,)
    data_storage, data_view, data_logical = _prepare_matrix_storage(data, rows, cols, stride)
    matrix_add_indexed_values_kernel_f32[grid](
        rows, cols, stride, alpha, indices_data, x, s, data_storage)
    if data_view is not None and data_logical is not None:
        data_logical.copy_(data_view)


# ---------------------------------------------------------------------------
# 5. matrix_add_to_elements_kernel_f32
#    for row: col=elements[row]; if col>=0: mat[row*stride+col] += alpha
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def matrix_add_to_elements_kernel_f32(
    alpha,          # float: value to add
    mat_ptr,        # float* mat                 (in-out dense matrix)
    rows,           # int: mat.rows
    cols,           # int: mat.cols
    stride,         # int: mat row stride
    elements,       # const int32_t* elements    [rows]  (column indices; -1 = skip)
):
    """
    for each row: col = elements[row]
    if col >= 0: mat[row * stride + col] += alpha

    MatrixIndexT_cuda = int32_t.  col=-1 means skip (masked out).

    Original: _cuda_matrix_add_to_elements<float> (cu-kernels.cu:1521)
    Grid: (rows,)  one program per matrix row
    """
    row = tl.program_id(0)
    mask_row = row < rows

    # The CUDA original guards `if (col >= 0)`, i.e. -1 is a legal "skip"
    # sentinel here.  Ascend's MTE issues masked lanes' addresses anyway, so
    # clamp col to 0 for the skip lanes: the -1 address would fall one element
    # below mat_ptr (device error 507035 when mat sits at an allocation-region
    # start).  Same clamp pattern as the copy_rows fix in copy_ops.py.
    col = tl.load(elements + row, mask=mask_row, other=-1)
    col_safe = tl.where(col >= 0, col, 0)
    mask_valid = mask_row & (col >= 0)

    old = tl.load(mat_ptr + row * stride + col_safe, mask=mask_valid, other=0.0)
    tl.store(mat_ptr + row * stride + col_safe, old + alpha, mask=mask_valid)


def matrix_add_to_elements_triton(alpha, mat, rows, cols, stride, elements):
    """Python launcher for matrix_add_to_elements_kernel_f32."""
    grid = (rows,)
    mat_storage, mat_view, mat_logical = _prepare_matrix_storage(mat, rows, cols, stride)
    matrix_add_to_elements_kernel_f32[grid](
        alpha, mat_storage, rows, cols, stride, elements)
    if mat_view is not None and mat_logical is not None:
        mat_logical.copy_(mat_view)


# ---------------------------------------------------------------------------
# 6. vector_copy_elements_kernel_f32
#    j = elements[i]
#    if not transpose: data[i] = src_mat[j + i * mat_stride]
#    else:             data[i] = src_mat[i + j * mat_stride]
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["dim", "mat_stride", "transpose"])
def vector_copy_elements_kernel_f32(
    data_ptr,       # float* data                [dim]
    dim,            # int: output vector length
    src_mat_ptr,    # const float* src_mat       (source matrix)
    mat_stride,     # int: source matrix row stride
    transpose,      # int32: 0=normal, 1=transposed
    elements,       # const int32_t* elements    [dim]  (column or row indices)
):
    """
    j = elements[i]
    if transpose == 0: data[i] = src_mat[j + i * mat_stride]
    else:              data[i] = src_mat[i + j * mat_stride]

    MatrixIndexT_cuda = int32_t.

    Original: _cuda_vector_copy_elements<float> (cu-kernels.cu:1480)
    Grid: (dim,)  one program per output element
    """
    i = tl.program_id(0)
    mask = i < dim

    j = tl.load(elements + i, mask=mask, other=0)

    idx_normal = j + i * mat_stride
    idx_trans  = i + j * mat_stride
    mat_idx    = tl.where(transpose == 0, idx_normal, idx_trans)

    val = tl.load(src_mat_ptr + mat_idx, mask=mask, other=0.0)
    tl.store(data_ptr + i, val, mask=mask)


def vector_copy_elements_triton(data, dim, src_mat, mat_stride, transpose, elements):
    """Python launcher for vector_copy_elements_kernel_f32."""
    # Keep this launch fully asynchronous.  Deriving an exact storage length
    # from ``elements.max().item()`` synchronizes CUDA, which is both
    # unnecessary for a raw-pointer Triton launch and invalid inside an L1
    # CUDA-event interval.  The caller owns the established MatrixDim ABI and
    # must provide storage covering its indices, exactly like native CUDA.
    src_storage = _as_tensor(src_mat)
    grid = (dim,)
    vector_copy_elements_kernel_f32[grid](
        data, dim, src_storage,
        mat_stride, transpose, elements)


# ---------------------------------------------------------------------------
# 7. sy_add_tr2_kernel_f32
#    S = beta * S + alpha * L^T * L
#    where L is the lower-triangular part of T (only rows >= i matter for col i)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["T_rows", "T_cols", "T_stride", "S_rows", "S_cols", "S_stride"])
def sy_add_tr2_kernel_f32(
    alpha,          # float: scale for L^T*L term
    beta,           # float: scale for existing S
    T_ptr,          # const float* T             (lower-triangular matrix)
    T_rows,         # int: T.rows
    T_cols,         # int: T.cols
    T_stride,       # int: T row stride
    S_ptr,          # float* S                   (symmetric output matrix)
    S_rows,         # int: S.rows
    S_cols,         # int: S.cols
    S_stride,       # int: S row stride
):
    """
    Symmetric rank update: S = beta*S + alpha*T^T*T (lower-triangular T)

    For each (i, j) with j <= i < rows:
      sum = sum_{k=i}^{rows-1} T[k*T_stride+i] * T[k*T_stride+j]
      S[i*S_stride+j] = alpha*sum + beta*S[i*S_stride+j]
      S[j*S_stride+i] = alpha*sum + beta*S[j*S_stride+i]  (skip if j==i)

    Grid: (T_rows * T_rows,)  pid encodes (i, j)
    Programs with j > i are masked and do nothing.

    Original: _sy_add_tr2<float> (cu-kernels.cu:753)
    Grid: (T_rows * T_rows,)  one program per (i, j) pair
    """
    pid = tl.program_id(0)
    rows = T_rows

    i = pid // rows
    j = pid % rows

    mask = (j <= i) & (i < rows)

    # Accumulate dot product of T[:,i] and T[:,j] for k in [i, rows)
    # Loop iterates over all k from 0 to rows-1, but only accumulates for k >= i
    sum_ = tl.zeros([], dtype=tl.float32)
    for k in range(0, rows):
        k_mask = mask & (k >= i)
        t_i = tl.load(T_ptr + k * T_stride + i, mask=k_mask, other=0.0)
        t_j = tl.load(T_ptr + k * T_stride + j, mask=k_mask, other=0.0)
        sum_ = sum_ + tl.where(k_mask, t_i * t_j, 0.0)

    # Apply the update once on the diagonal.  Although the legacy CUDA
    # source issues two aliased stores there, its effective ABI/baseline is
    # the usual symmetric rank update (one beta recurrence).
    s_ij_old = tl.load(S_ptr + i * S_stride + j, mask=mask, other=0.0)
    s_ij = alpha * sum_ + beta * s_ij_old
    tl.store(S_ptr + i * S_stride + j, s_ij, mask=mask)

    # Update S[j,i] for off-diagonal entries; the native kernel's second
    # store aliases the first one on the diagonal and is handled above.
    off_diag = mask & (j != i)
    s_ji_old = tl.load(S_ptr + j * S_stride + i, mask=off_diag, other=0.0)
    tl.store(S_ptr + j * S_stride + i,
             alpha * sum_ + beta * s_ji_old, mask=off_diag)


def sy_add_tr2_triton(alpha, beta, T, T_rows, T_cols, T_stride,
                       S, S_rows, S_cols, S_stride):
    """Python launcher for sy_add_tr2_kernel_f32."""
    grid = (T_rows * T_rows,)
    sy_add_tr2_kernel_f32[grid](
        alpha, beta, T, T_rows, T_cols, T_stride,
        S, S_rows, S_cols, S_stride)


def matrix_lookup_generic(data, rows, cols, stride, indices_data, indices_size, output):
    mat = _matrix_view(data, rows, cols, stride)
    idx = decode_index_pairs(indices_data, indices_size)
    _as_tensor(output).copy_(mat[idx[:, 0], idx[:, 1]])
    return output


def comp_obj_deriv_generic(x_data, s, z, z_rows, z_cols, z_stride,
                           z2, z2_rows, z2_cols, z2_stride, t):
    if int(s) == 0:
        return z2, t
    z_view = _matrix_view(z, z_rows, z_cols, z_stride)
    z2_view = _matrix_view(z2, z2_rows, z2_cols, z2_stride)
    t_t = _as_tensor(t)
    rows_idx, cols_idx, weights = decode_matrix_elements(x_data, s)
    z_vals = z_view[rows_idx, cols_idx]
    z2_view.index_put_((rows_idx, cols_idx), weights / z_vals, accumulate=True)
    t_t.zero_()
    t_t[0] = torch.sum(weights * torch.log(z_vals))
    t_t[1] = torch.sum(weights)
    return z2, t


def matrix_add_elements_generic(data, rows, cols, stride, alpha, x_data, num_elements):
    if int(num_elements) == 0:
        return data
    mat = _matrix_view(data, rows, cols, stride)
    rows_idx, cols_idx, weights = decode_matrix_elements(x_data, num_elements)
    mat.index_put_((rows_idx, cols_idx), float(alpha) * weights.to(mat.dtype), accumulate=True)
    return data


def matrix_add_indexed_values_generic(rows, cols, stride, alpha, indices_data, x, s, data):
    if int(s) == 0:
        return data
    mat = _matrix_view(data, rows, cols, stride)
    idx = decode_index_pairs(indices_data, s)
    vals = _as_tensor(x).reshape(-1)[: int(s)].to(mat.dtype) * float(alpha)
    mat.index_put_((idx[:, 0], idx[:, 1]), vals, accumulate=True)
    return data


def matrix_add_to_elements_generic(alpha, mat, rows, cols, stride, elements):
    mat_view = _matrix_view(mat, rows, cols, stride)
    elems = _as_tensor(elements).reshape(-1)[: int(rows)].long()
    row_idx = torch.arange(int(rows), device=mat_view.device)
    valid = elems >= 0
    mat_view.index_put_(
        (row_idx[valid], elems[valid]),
        torch.full((int(valid.sum().item()),), float(alpha), device=mat_view.device, dtype=mat_view.dtype),
        accumulate=True,
    )
    return mat


def vector_copy_elements_generic(data, dim, src_mat, mat_stride, transpose, elements):
    out = _as_tensor(data).reshape(-1)[: int(dim)]
    src = _as_tensor(src_mat)
    idx = _as_tensor(elements).reshape(-1)[: int(dim)].long()
    if int(transpose) == 0:
        src_view = _matrix_view(src, dim, int(idx.max().item()) + 1, mat_stride)
        out.copy_(src_view[torch.arange(int(dim), device=src_view.device), idx].to(out.dtype))
    else:
        src_view = _matrix_view(src, int(idx.max().item()) + 1, dim, mat_stride)
        out.copy_(src_view[idx, torch.arange(int(dim), device=src_view.device)].to(out.dtype))
    return data


def sy_add_tr2_generic(alpha, beta, T, T_rows, T_cols, T_stride, S, S_rows, S_cols, S_stride):
    t_view = _matrix_view(T, T_rows, T_cols, T_stride)
    s_view = _matrix_view(S, S_rows, S_cols, S_stride)
    lower = torch.tril(t_view)
    s_view.copy_(float(beta) * s_view + float(alpha) * (lower.transpose(0, 1) @ lower))
    return S


# ---------------------------------------------------------------------------
# NPU launchers
# ---------------------------------------------------------------------------

def matrix_lookup_npu(data, rows, cols, stride, indices_data, indices_size, output):
    matrix_lookup_triton(data, rows, cols, stride, indices_data, indices_size, output)
    return output


def comp_obj_deriv_npu(x_data, s, z, z_rows, z_cols, z_stride, z2, z2_rows, z2_cols, z2_stride, t):
    comp_obj_deriv_triton(x_data, s, z, z_rows, z_cols, z_stride, z2, z2_rows, z2_cols, z2_stride, t)
    return z2, t


def matrix_add_elements_npu(data, rows, cols, stride, alpha, x_data, num_elements):
    matrix_add_elements_triton(data, rows, cols, stride, alpha, x_data, num_elements)
    return data


def matrix_add_indexed_values_npu(rows, cols, stride, alpha, indices_data, x, s, data):
    matrix_add_indexed_values_triton(rows, cols, stride, alpha, indices_data, x, s, data)
    return data


def matrix_add_to_elements_npu(alpha, mat, rows, cols, stride, elements):
    matrix_add_to_elements_triton(alpha, mat, rows, cols, stride, elements)
    return mat


def vector_copy_elements_npu(data, dim, src_mat, mat_stride, transpose, elements):
    vector_copy_elements_triton(data, dim, src_mat, mat_stride, int(transpose), elements)
    return data


def sy_add_tr2_npu(alpha, beta, T, T_rows, T_cols, T_stride, S, S_rows, S_cols, S_stride):
    # Keep NPU stable by using torch matmul fallback for this runtime-sized reduction.
    t2d = T.view(T_rows, T_stride)[:, :T_cols]
    l = torch.tril(t2d)
    s_ref = alpha * (l.transpose(0, 1) @ l)
    s2d = S.view(S_rows, S_stride)[:, :S_cols]
    s2d.copy_(beta * s2d + s_ref)
    return S
