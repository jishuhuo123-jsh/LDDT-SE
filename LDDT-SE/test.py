"""
LDDT-SE 测试评估脚本

在 VoiceBank-DEMAND 测试集上评估模型，计算 PESQ、STOI、SI-SDR 指标。
"""

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import os
import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from pesq import pesq
from pystoi import stoi

from env import AttrDict
from datasets.dataset import Val_Dataset, mag_pha_stft, mag_pha_istft, get_dataset_filelist
from models.generator import MUSE
from utils import load_checkpoint, scan_checkpoint


def calculate_sisdr(clean, enhanced, eps=1e-8):
    """
    计算 Scale-Invariant Signal-to-Distortion Ratio (SI-SDR)

    Args:
        clean:     (T,) numpy array
        enhanced:  (T,) numpy array
    Returns:
        SI-SDR in dB
    """
    clean = clean - np.mean(clean)
    enhanced = enhanced - np.mean(enhanced)

    dot = np.sum(clean * enhanced)
    s_target = dot * clean / (np.sum(clean ** 2) + eps)
    e_noise = enhanced - s_target

    sisdr = 10 * np.log10(np.sum(s_target ** 2) / (np.sum(e_noise ** 2) + eps) + eps)
    return sisdr


def evaluate(model, test_loader, device, h):
    """
    在测试集上评估模型

    Returns:
        dict: {'pesq': float, 'stoi': float, 'sisdr': float}
    """
    model.eval()
    pesq_scores = []
    stoi_scores = []
    sisdr_scores = []

    n_fft = h.n_fft
    hop_size = h.hop_size
    win_size = h.win_size
    compress_factor = h.compress_factor
    sr = h.sampling_rate
    segment_size = h.segment_size

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            clean_audio, noisy_audio = batch
            clean_audio = clean_audio.to(device)
            noisy_audio = noisy_audio.to(device)

            orig_size = noisy_audio.size(1)

            # 分段处理长语音
            if noisy_audio.size(1) >= segment_size:
                num_segments = noisy_audio.size(1) // segment_size
                last_segment_size = noisy_audio.size(1) % segment_size
                if last_segment_size > 0:
                    last_segment = noisy_audio[:, -segment_size:]
                    noisy_audio_trim = noisy_audio[:, :-last_segment_size]
                    segments = list(torch.split(noisy_audio_trim, segment_size, dim=1))
                    segments.append(last_segment)
                    reshapelast = 1
                else:
                    segments = torch.split(noisy_audio, segment_size, dim=1)
                    reshapelast = 0
            else:
                padded_zeros = torch.zeros(1, segment_size - noisy_audio.size(1)).to(device)
                noisy_audio_padded = torch.cat((noisy_audio, padded_zeros), dim=1)
                segments = [noisy_audio_padded]
                reshapelast = 0

            # 逐段增强
            processed_segments = []
            for i, segment in enumerate(segments):
                noisy_amp, noisy_pha, _ = mag_pha_stft(segment, n_fft, hop_size, win_size, compress_factor)
                amp_g, pha_g, _ = model(noisy_amp, noisy_pha)
                audio_g = mag_pha_istft(amp_g, pha_g, n_fft, hop_size, win_size, compress_factor)
                audio_g = audio_g.squeeze()
                if reshapelast == 1 and i == len(segments) - 2:
                    audio_g = audio_g[:-(segment_size - last_segment_size)]
                processed_segments.append(audio_g)

            processed_audio = torch.cat(processed_segments, dim=-1)
            enhanced_audio = processed_audio[:orig_size].cpu().numpy()
            clean_np = clean_audio.squeeze().cpu().numpy()

            # 确保长度一致
            min_len = min(len(clean_np), len(enhanced_audio))
            clean_np = clean_np[:min_len]
            enhanced_audio = enhanced_audio[:min_len]

            # 计算指标
            try:
                pesq_score = pesq(sr, clean_np, enhanced_audio, 'wb')
            except Exception:
                pesq_score = -1

            try:
                stoi_score = stoi(clean_np, enhanced_audio, sr, extended=False)
            except Exception:
                stoi_score = -1

            sisdr_score = calculate_sisdr(clean_np, enhanced_audio)

            if pesq_score >= -0.5:  # 过滤异常值
                pesq_scores.append(pesq_score)
            if stoi_score >= 0:
                stoi_scores.append(stoi_score)
            sisdr_scores.append(sisdr_score)

    results = {
        'pesq': np.mean(pesq_scores) if pesq_scores else 0,
        'stoi': np.mean(stoi_scores) if stoi_scores else 0,
        'sisdr': np.mean(sisdr_scores) if sisdr_scores else 0,
        'num_samples': len(sisdr_scores)
    }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='模型 checkpoint 路径')
    parser.add_argument('--config', type=str, default='config.json', help='配置文件路径')
    parser.add_argument('--input_clean_wavs_dir', default='../data/voicebank/test/clean')
    parser.add_argument('--input_noisy_wavs_dir', default='../data/voicebank/test/noisy')
    parser.add_argument('--input_training_file', default='VoiceBank+DEMAND/training.txt')
    parser.add_argument('--input_validation_file', default='VoiceBank+DEMAND/test.txt')
    args = parser.parse_args()

    with open(args.config) as f:
        h = AttrDict(json.loads(f.read()))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载模型
    model = MUSE(h).to(device)
    state_dict = load_checkpoint(args.checkpoint, device)
    model.load_state_dict(state_dict['generator'])
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model Parameters: {num_params:,}")

    # 创建数据集
    _, test_indexes = get_dataset_filelist(args)
    testset = Val_Dataset(
        test_indexes, args.input_clean_wavs_dir, args.input_noisy_wavs_dir,
        h.segment_size, h.n_fft, h.hop_size, h.win_size, h.sampling_rate, h.compress_factor,
        split=False, shuffle=False, n_cache_reuse=0, device=device
    )
    test_loader = DataLoader(testset, batch_size=1, shuffle=False, num_workers=0)

    # 评估
    print(f"\nEvaluating on {len(testset)} test samples...")
    results = evaluate(model, test_loader, device, h)

    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"PESQ:    {results['pesq']:.4f}")
    print(f"STOI:    {results['stoi']:.4f} ({results['stoi']*100:.2f}%)")
    print(f"SI-SDR:  {results['sisdr']:.4f} dB")
    print(f"Samples: {results['num_samples']}")
    print("=" * 50)


if __name__ == '__main__':
    main()
