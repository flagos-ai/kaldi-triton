"""Check all 32 C ABI window-processing flag selections against original JIT.

This is a dispatch-contract test, separate from the CPU numerical oracles in
test_npu_rt_r2_grid.py. Fixtures include inactive frames and strided padding.
"""
import itertools
import torch
import torch_npu  # noqa: F401


def test_flags(call_abi):
    from kernels.cudafeat.batched_spectral import batched_process_window_kernel_f32
    names = ('remove_dc_offset', 'need_raw_log_energy', 'compute_log_energy',
             'has_dither', 'has_preemph')
    lane_count, frames, length, stride = 2, 3, 4, 7
    desc = torch.zeros(lane_count, 7, dtype=torch.int32)
    desc[:, 0] = torch.arange(lane_count); desc[:, 3] = frames; desc[0, 3] = frames-1
    desc = desc.npu()
    source = torch.tensor([1., 2., 4., 8., 99., 99., 99.]).repeat(lane_count*frames, 1)
    noise = torch.tensor([-.5, .25, 1., 2., 91., 91., 91.]).repeat(lane_count*frames, 1)
    window = torch.tensor([1., .5, .25, .125]).npu()
    for bits in itertools.product((False, True), repeat=5):
        flags = dict(zip(names, bits))
        w_j, w_a = source.npu(), source.npu()
        t_j, t_a = noise.npu(), noise.npu()
        e_j = torch.full((lane_count, frames+2), -77.).npu(); e_a = e_j.clone()
        torch.npu.synchronize()
        batched_process_window_kernel_f32[(frames, lane_count)](
            desc, lane_count, frames, length, .5, 1e-6, .5,
            e_j, frames+2, window, t_j, stride, w_j, stride,
            **flags, BLOCK=256)
        torch.npu.synchronize()
        call_abi('batched_spectral', 'batched_process_window_f32', lanes_data=desc,
                 num_lanes=lane_count, max_chunk_frames=frames, frame_length=length,
                 dither=.5, energy_floor=1e-6, preemph_coeff=.5, log_energy=e_a,
                 lde=frames+2, windowing=window, tmp_windows=t_a, ldt=stride,
                 windows=w_a, ldw=stride, **flags)
        for name, actual, expected in [('windows',w_a,w_j), ('scratch',t_a,t_j), ('energy',e_a,e_j)]:
            try:
                torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=1e-5, atol=1e-5, equal_nan=True)
            except AssertionError as e:
                raise AssertionError(f'C ABI flag selection {flags}, {name}: {e}') from e
    print('PASS spectral flag dispatch: all 32 combinations', flush=True)


if __name__ == '__main__':
    from test_npu_rt_r2_grid import call
    test_flags(call)
