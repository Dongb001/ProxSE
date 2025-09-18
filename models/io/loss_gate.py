import torch
import torch.nn.functional as F

def gate_loss(gate_logits, S_dir_time, stft_obj, p=1.0, eps=1e-6, delta=1e-6):
    """
    简单的 L_gate（全段交叉熵），bf32 做归一化与 log 等敏感操作以提高混合精度稳定性。
    Args:
      gate_logits: (B, T, F) 或 (B, 1, T, F)  raw logits from gate module (any dtype)
      S_dir_time:  (B, N) time-domain direct-path target (yr). We compute STFT magnitude from it.
      stft_obj:    optional object with method stft(x) -> (Yr, _) returning complex STFT with shape (B, F, T) or similar.
      p: power for Q construction, default=1.0
      eps, delta: numerical stability constants
    Returns:
      loss: scalar Tensor (float32)
    """

    # print('logist.shape', gate_logits.shape)
    # print('direct',S_dir_time.shape)
    # Expect stft_obj.stft returns (complex_stft, whatever) with shape (B, F, T) or (B, T, F)
    if stft_obj is not None:
      Yr_complex, _ = stft_obj.stft(S_dir_time)  # adapt to your stft API
      # print('Y.shape', Yr_complex.shape)
      # normalize/reorder to (B, T, F)
      # Many STFT libs return (B, F, T) complex; convert to (B, T, F)
      if Yr_complex.dim() == 3 and Yr_complex.shape[1] != S_dir_time.shape[1]:
          # guess (B, F, T)
          Yr = Yr_complex.permute(0, 2, 1)  # (B, T, F)
      else:
          Yr = Yr_complex  # assume already (B, T, F)
      S_dir_mag = Yr.abs()
      # print('S_dir_mag.shape', S_dir_mag.shape)
    

    # make sure shapes: gate_logits (B,T,F) or (B,1,T,F)
    if gate_logits.dim() == 4 and gate_logits.shape[1] == 1:
        gate_logits = gate_logits.squeeze(1)  # -> (B,T,F)

    # Cast to float32 for sensitive ops
    gate_logits_f32 = gate_logits.to(torch.float32)
    S_dir_mag_f32 = S_dir_mag.to(torch.float32)

    # non-negative scores from gate logits (softplus stable)
    gate_pos = F.softplus(gate_logits_f32)  # (B,T,F) >=0

    # Q_raw from S_dir magnitude: (|S_dir|^2)^p = |S_dir|^(2p)
    Q_raw = (S_dir_mag_f32.pow(2)).pow(p)  # (B,T,F)

    # denominators: sums in fp32
    denom_gate = gate_pos.sum(dim=(1,2), keepdim=True).clamp(min=eps)  # (B,1,1)
    denom_Q    = Q_raw.sum(dim=(1,2), keepdim=True).clamp(min=eps)

    P_gate = gate_pos / denom_gate  # (B,T,F), fp32
    Q = Q_raw / denom_Q             # (B,T,F), fp32

    # cross-entropy - sum Q * log P  (fp32)
    logP = torch.log(P_gate + delta)
    CE_per_sample = - (Q * logP).sum(dim=(1,2))  # (B,)

    loss = CE_per_sample.mean()
    # print('loss_gate', loss)
    return loss
