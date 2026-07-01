"""
LDDT-SE 单文件推理脚本

对单个含噪语音文件进行增强，并输出增强后的音频。
"""

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import os
import argparse
import json
import torch
import numpy as np
import soundfile as sf

from env import AttrDict
from datasets.dataset import mag_pha_stft, mag_pha_istft
from models.generator import MUSE
from utils import load_checkpoint


def enhance_file(model, noisy_audio, device, h):
    """
    对单个音频进行增强

    Args:
        model: MUSE 模型
        noisy_audio: (1, T) tensor, 含噪语音
        device: torch device
        h: 配置

    Returns:
        enhanced_audio: (T,) numpy array
    """
    model.eval()
    n_fft = h.n_fft
    hop_size = h.hop_size
    win_size = h.win_size
    compress_factor = h.compress_factor
    segment_size = h.segment_size

    with torch.no_grad():
        noisy_audio = noisy_audio.to(device)
        orig_size = noisy_audio.size(1)

        # 分段处理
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

    return enhanced_audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='输入含噪语音路径')
    parser.add_argument('--output', type=str, required=True, help='输出增强语音路径')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型 checkpoint 路径')
    parser.add_argument('--config', type=str, default='config.json', help='配置文件路径')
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

    # 加载音频
    import librosa
    noisy_audio, sr = librosa.load(args.input, sr=h.sampling_rate)
    print(f"Input: {args.input} ({len(noisy_audio)/sr:.2f}s, {sr}Hz)")

    noisy_tensor = torch.FloatTensor(noisy_audio).unsqueeze(0)

    # 增强
    enhanced = enhance_file(model, noisy_tensor, device, h)

    # 保存
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    sf.write(args.output, enhanced, sr)
    print(f"Output: {args.output} ({len(enhanced)/sr:.2f}s)")
    print("Done!")


if __name__ == '__main__':
    main()
