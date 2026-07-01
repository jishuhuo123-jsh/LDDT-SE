"""
生成论文所需图表

图4: 训练Loss曲线
图5: 验证PESQ曲线
图6: 频谱图对比 (含噪 / 增强 / 干净 / 噪声)
"""

import os
import argparse
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 设置中文字体（Windows）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from env import AttrDict
from datasets.dataset import Val_Dataset, mag_pha_stft, mag_pha_istft, get_dataset_filelist
from models.generator import MUSE
from utils import load_checkpoint


def plot_loss_curve(log_dir, save_path='figures/fig4_loss_curve.png'):
    """图4: 训练Loss曲线"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    ea = EventAccumulator(log_dir)
    ea.Reload()

    tags = ea.Tags()['scalars']
    print(f"Available tags: {tags}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('训练损失曲线', fontsize=14, fontweight='bold')

    loss_names = [
        ('Training/Total Loss', '总损失'),
        ('Training/Spectral Loss', '频谱损失'),
        ('Training/SI-SNR Loss', 'SI-SNR 损失'),
        ('Training/STFT Loss', 'STFT 损失'),
        ('Training/Magnitude Loss', '幅度损失'),
        ('Training/Phase Loss', '相位损失'),
    ]

    for idx, (tag, title) in enumerate(loss_names):
        ax = axes[idx // 3][idx % 3]
        if tag in tags:
            events = ea.Scalars(tag)
            steps = [e.step for e in events]
            values = [e.value for e in events]
            ax.plot(steps, values, linewidth=0.8, color='#2196F3')
            ax.set_title(title, fontsize=11)
            ax.set_xlabel('训练步数', fontsize=10)
            ax.set_ylabel('损失值', fontsize=10)
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, f'{tag}\n未找到', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_pesq_curve(log_dir, save_path='figures/fig5_pesq_curve.png'):
    """图5: 验证PESQ曲线"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    ea = EventAccumulator(log_dir)
    ea.Reload()

    tags = ea.Tags()['scalars']

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    if 'Validation/PESQ Score' in tags:
        events = ea.Scalars('Validation/PESQ Score')
        steps = [e.step for e in events]
        values = [e.value for e in events]
        ax.plot(steps, values, linewidth=2, color='#4CAF50', marker='o', markersize=4)
        ax.axhline(y=1.97, color='gray', linestyle='--', alpha=0.5, label='含噪语音 (1.97)')
        ax.axhline(y=2.68, color='orange', linestyle='--', alpha=0.5, label='DCCRN (2.68)')
        ax.set_xlabel('训练步数', fontsize=12)
        ax.set_ylabel('PESQ 分数', fontsize=12)
        ax.set_title('验证集 PESQ 分数', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        # 标注最终值
        ax.annotate(f'{values[-1]:.3f}',
                    xy=(steps[-1], values[-1]),
                    xytext=(steps[-1] - steps[-1]*0.15, values[-1] + 0.05),
                    fontsize=11, fontweight='bold', color='#4CAF50',
                    arrowprops=dict(arrowstyle='->', color='#4CAF50'))
    else:
        ax.text(0.5, 0.5, '未找到 PESQ 验证数据',
                ha='center', va='center', transform=ax.transAxes, fontsize=14)
        ax.set_title('验证集 PESQ 分数', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_spectrograms(checkpoint_path, config_path='config.json',
                      sample_indices=(0, 1), save_path='figures/fig6_spectrograms.png'):
    """图6: 频谱图对比 (两条录音，每条3张：含噪/增强/干净)"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(config_path) as f:
        h = AttrDict(json.loads(f.read()))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载模型
    model = MUSE(h).to(device)
    state_dict = load_checkpoint(checkpoint_path, device)
    model.load_state_dict(state_dict['generator'])
    model.eval()

    # 加载测试样本列表
    _, test_indexes = get_dataset_filelist(type('obj', (object,), {
        'input_training_file': 'VoiceBank+DEMAND/training.txt',
        'input_validation_file': 'VoiceBank+DEMAND/test.txt'
    })())

    import librosa

    n_fft = h.n_fft
    hop_size = h.hop_size

    def get_spec(audio):
        S = np.abs(np.array([np.fft.rfft(audio[i:i+n_fft], n=n_fft)
                             for i in range(0, len(audio) - n_fft, hop_size)]))
        return 20 * np.log10(S + 1e-8).T

    def enhance(noisy_audio):
        noisy_tensor = torch.FloatTensor(noisy_audio).unsqueeze(0).to(device)
        with torch.no_grad():
            noisy_amp, noisy_pha, _ = mag_pha_stft(noisy_tensor, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            amp_g, pha_g, _ = model(noisy_amp, noisy_pha)
            audio_g = mag_pha_istft(amp_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            return audio_g.squeeze().cpu().numpy()

    # 绘图 (2行3列，每行一条录音)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle('频谱图对比', fontsize=14, fontweight='bold')

    vmin, vmax = -80, 20
    col_titles = ['(a) 含噪语音', '(b) 增强语音', '(c) 干净语音']

    for row, sample_idx in enumerate(sample_indices):
        filename = test_indexes[sample_idx]
        clean_audio, _ = librosa.load(f'../data/voicebank/test/clean/{filename}.wav', sr=h.sampling_rate)
        noisy_audio, _ = librosa.load(f'../data/voicebank/test/noisy/{filename}.wav', sr=h.sampling_rate)
        enhanced_audio = enhance(noisy_audio)

        min_len = min(len(clean_audio), len(noisy_audio), len(enhanced_audio))
        specs = [get_spec(noisy_audio[:min_len]), get_spec(enhanced_audio[:min_len]), get_spec(clean_audio[:min_len])]
        duration = min_len / h.sampling_rate

        for col, (spec, title) in enumerate(zip(specs, col_titles)):
            ax = axes[row][col]
            im = ax.imshow(spec, aspect='auto', origin='lower', cmap='inferno', vmin=vmin, vmax=vmax,
                           extent=[0, duration, 0, h.sampling_rate/2])
            ax.set_ylim(0, 8000)
            ax.set_ylabel('频率 (Hz)', fontsize=10)
            ax.set_xlabel('时间 (s)', fontsize=10)
            if row == 0:
                ax.set_title(title, fontsize=12, fontweight='bold')
            if col == 0:
                ax.set_ylabel(f'样本{row+1} ({filename})\n频率 (Hz)', fontsize=10)

    # colorbar
    fig.subplots_adjust(right=0.90)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.012, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='幅度 (dB)')

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', default='lddt_se_checkpoints/logs', help='TensorBoard 日志目录')
    parser.add_argument('--checkpoint', default='lddt_se_checkpoints/g_00070000', help='模型 checkpoint 路径')
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--sample_idx', type=int, nargs=2, default=[0, 1], help='两条测试样本的索引')
    parser.add_argument('--output_dir', default='figures', help='输出目录')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 图4: Loss曲线
    if os.path.isdir(args.log_dir):
        print("\n=== 生成图4: 训练Loss曲线 ===")
        plot_loss_curve(args.log_dir, f'{args.output_dir}/fig4_loss_curve.png')
    else:
        print(f"\n=== 跳过图4 (日志目录 {args.log_dir} 不存在) ===")

    # 图5: PESQ曲线
    if os.path.isdir(args.log_dir):
        print("\n=== 生成图5: 验证PESQ曲线 ===")
        plot_pesq_curve(args.log_dir, f'{args.output_dir}/fig5_pesq_curve.png')
    else:
        print(f"\n=== 跳过图5 (日志目录 {args.log_dir} 不存在) ===")

    # 图6: 频谱图
    if args.checkpoint and os.path.isfile(args.checkpoint):
        print("\n=== 生成图6: 频谱图对比 ===")
        plot_spectrograms(args.checkpoint, args.config, tuple(args.sample_idx),
                         f'{args.output_dir}/fig6_spectrograms.png')
    else:
        print(f"\n=== 跳过图6 (checkpoint {args.checkpoint} 不存在) ===")

    print("\n完成!")


if __name__ == '__main__':
    main()
