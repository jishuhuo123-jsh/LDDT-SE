"""
联合损失函数 (创新点4)

L_total = λ₁ · L_spectral + λ₂ · L_SISNR + λ₃ · L_STFT_multi

融合频谱收敛损失（约束幅度谱精度）、SI-SNR损失（约束时域信噪比）
和多分辨率STFT损失（从多个时频分辨率角度约束频谱一致性）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConvergenceLoss(nn.Module):
    """
    频谱收敛损失

    L_sc = ‖S_clean - S_enhanced‖_F / ‖S_clean‖_F

    直接约束增强后频谱与干净频谱的接近程度。
    """

    def __init__(self):
        super().__init__()

    def forward(self, clean_mag, enhanced_mag):
        """
        Args:
            clean_mag:     (B, F, T) 干净语音幅度谱
            enhanced_mag:  (B, F, T) 增强语音幅度谱
        Returns:
            scalar loss
        """
        return torch.norm(clean_mag - enhanced_mag, p='fro') / (torch.norm(clean_mag, p='fro') + 1e-8)


class LogMagnitudeLoss(nn.Module):
    """
    对数幅度谱 L1 损失

    L_mag = mean(|log(S_clean) - log(S_enhanced)|)

    对低幅度区域更敏感，有助于恢复弱语音成分。
    """

    def __init__(self):
        super().__init__()

    def forward(self, clean_mag, enhanced_mag):
        """
        Args:
            clean_mag:     (B, F, T)
            enhanced_mag:  (B, F, T)
        Returns:
            scalar loss
        """
        clean_log = torch.log(clean_mag + 1e-8)
        enhanced_log = torch.log(enhanced_mag + 1e-8)
        return F.l1_loss(enhanced_log, clean_log)


class SISNRLoss(nn.Module):
    """
    Scale-Invariant Signal-to-Noise Ratio (SI-SNR) Loss

    对缩放不敏感的信噪比，直接优化时域信号质量。

    s_target = <s_hat, s> · s / <s, s>
    e_noise = s_hat - s_target
    SI-SNR = 10 · log10(‖s_target‖² / ‖e_noise‖²)
    L_SISNR = -SI-SNR
    """

    def __init__(self):
        super().__init__()

    def forward(self, clean, enhanced):
        """
        Args:
            clean:    (B, T) 干净语音波形
            enhanced: (B, T) 增强语音波形
        Returns:
            scalar loss (负 SI-SNR)
        """
        # 减去均值（零均值化）
        clean = clean - torch.mean(clean, dim=-1, keepdim=True)
        enhanced = enhanced - torch.mean(enhanced, dim=-1, keepdim=True)

        # 计算 s_target（投影）
        dot = torch.sum(clean * enhanced, dim=-1, keepdim=True)
        s_target = dot * clean / (torch.sum(clean ** 2, dim=-1, keepdim=True) + 1e-8)

        # 计算 e_noise（正交分量）
        e_noise = enhanced - s_target

        # SI-SNR
        si_snr = 10 * torch.log10(
            torch.sum(s_target ** 2, dim=-1) / (torch.sum(e_noise ** 2, dim=-1) + 1e-8) + 1e-8
        )

        return -si_snr.mean()


class MultiResolutionSTFTLoss(nn.Module):
    """
    多分辨率 STFT 损失

    使用多组不同参数的 STFT，从多个时间-频率分辨率角度约束：

    L_STFT_multi = (1/K) · Σ_k [ L_sc(k) + L_mag(k) ]

    每组计算 spectral convergence + log-magnitude L1。
    """

    def __init__(self, fft_sizes=[512, 1024, 2048], hop_sizes=[128, 256, 512], win_sizes=[512, 1024, 2048]):
        super().__init__()
        assert len(fft_sizes) == len(hop_sizes) == len(win_sizes)
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_sizes = win_sizes

    def stft_magnitude(self, x, fft_size, hop_size, win_size):
        """计算 STFT 幅度谱"""
        window = torch.hann_window(win_size).to(x.device)
        stft = torch.stft(
            x, fft_size, hop_length=hop_size, win_length=win_size,
            window=window, center=True, pad_mode='reflect',
            normalized=False, return_complex=True
        )
        return torch.abs(stft)

    def forward(self, clean, enhanced):
        """
        Args:
            clean:    (B, T) 干净语音波形
            enhanced: (B, T) 增强语音波形
        Returns:
            scalar loss
        """
        total_loss = 0.0
        for fft_size, hop_size, win_size in zip(self.fft_sizes, self.hop_sizes, self.win_sizes):
            clean_mag = self.stft_magnitude(clean, fft_size, hop_size, win_size)
            enhanced_mag = self.stft_magnitude(enhanced, fft_size, hop_size, win_size)

            # Spectral Convergence
            sc_loss = torch.norm(clean_mag - enhanced_mag, p='fro') / (torch.norm(clean_mag, p='fro') + 1e-8)

            # Log Magnitude L1
            clean_log = torch.log(clean_mag + 1e-8)
            enhanced_log = torch.log(enhanced_mag + 1e-8)
            mag_loss = F.l1_loss(enhanced_log, clean_log)

            total_loss += (sc_loss + mag_loss)

        return total_loss / len(self.fft_sizes)


class CombinedLoss(nn.Module):
    """
    联合损失函数

    L_total = λ₁ · L_spectral + λ₂ · L_SISNR + λ₃ · L_STFT_multi

    同时保留 MUSE 原有的相位损失和复数损失用于稳定训练。
    """

    def __init__(self, lambda_spectral=0.4, lambda_sisnr=0.2, lambda_stft=0.4,
                 lambda_mag=0.9, lambda_pha=0.3, lambda_com=0.1):
        super().__init__()
        self.lambda_spectral = lambda_spectral
        self.lambda_sisnr = lambda_sisnr
        self.lambda_stft = lambda_stft
        self.lambda_mag = lambda_mag
        self.lambda_pha = lambda_pha
        self.lambda_com = lambda_com

        self.spectral_loss = SpectralConvergenceLoss()
        self.sisnr_loss = SISNRLoss()
        self.stft_loss = MultiResolutionSTFTLoss(
            fft_sizes=[512, 1024, 2048],
            hop_sizes=[128, 256, 512],
            win_sizes=[512, 1024, 2048]
        )

    def forward(self, clean_audio, enhanced_audio, clean_mag, enhanced_mag,
                clean_pha, enhanced_pha, clean_com, enhanced_com):
        """
        Args:
            clean_audio:     (B, T) 干净语音
            enhanced_audio:  (B, T) 增强语音
            clean_mag:       (B, F, T) 干净幅度谱
            enhanced_mag:    (B, F, T) 增强幅度谱
            clean_pha:       (B, F, T) 干净相位谱
            enhanced_pha:    (B, F, T) 增强相位谱
            clean_com:       (B, F, T, 2) 干净复数谱
            enhanced_com:    (B, F, T, 2) 增强复数谱

        Returns:
            total_loss, loss_dict (用于日志记录)
        """
        # 频谱收敛损失
        loss_spectral = self.spectral_loss(clean_mag, enhanced_mag)

        # SI-SNR 损失
        loss_sisnr = self.sisnr_loss(clean_audio, enhanced_audio)

        # 多分辨率 STFT 损失
        loss_stft = self.stft_loss(clean_audio, enhanced_audio)

        # 保持 MUSE 原有的幅度/相位/复数损失
        loss_mag = F.mse_loss(clean_mag, enhanced_mag)
        loss_com = F.mse_loss(clean_com, enhanced_com) * 2

        # 联合损失
        total_loss = (
            self.lambda_spectral * loss_spectral +
            self.lambda_sisnr * loss_sisnr +
            self.lambda_stft * loss_stft +
            self.lambda_mag * loss_mag +
            self.lambda_com * loss_com
        )

        loss_dict = {
            'total': total_loss.item(),
            'spectral': loss_spectral.item(),
            'sisnr': loss_sisnr.item(),
            'stft': loss_stft.item(),
            'mag': loss_mag.item(),
            'com': loss_com.item(),
        }

        return total_loss, loss_dict
