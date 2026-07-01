"""
LDDT-SE 训练脚本

基于 MUSE 框架改进，去掉了 GAN (Discriminator)，使用联合损失函数训练。
"""

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import os
import time
import argparse
import json
import signal
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DistributedSampler, DataLoader
import torch.multiprocessing as mp
from torch.distributed import init_process_group
from torch.nn.parallel import DistributedDataParallel
from env import AttrDict, build_env
from datasets.dataset import Val_Dataset, Dataset, mag_pha_stft, mag_pha_istft, get_dataset_filelist
from models.generator import MUSE, pesq_score, phase_losses
from utils import scan_checkpoint, load_checkpoint, save_checkpoint
from loss import CombinedLoss

torch.backends.cudnn.benchmark = True

# Ctrl+C 保存 checkpoint 的全局状态
_interrupt_state = {}

def _save_on_interrupt(signum, frame):
    """Ctrl+C 时自动保存 checkpoint"""
    if _interrupt_state:
        print("\n\nInterrupted! Saving checkpoint...")
        cp_path = "{}/g_{:08d}".format(
            _interrupt_state['checkpoint_path'],
            _interrupt_state['steps']
        )
        save_checkpoint(cp_path, {
            'generator': _interrupt_state['generator'].state_dict(),
            'optim_g': _interrupt_state['optim_g'].state_dict(),
            'steps': _interrupt_state['steps'],
            'epoch': _interrupt_state['epoch']
        })
        print(f"Checkpoint saved to {cp_path}")
    exit(0)


def train(rank, a, h):
    if h.num_gpus > 1:
        init_process_group(backend=h.dist_config['dist_backend'], init_method=h.dist_config['dist_url'],
                           world_size=h.dist_config['world_size'] * h.num_gpus, rank=rank)

    torch.cuda.manual_seed(h.seed)
    device = torch.device('cuda:{:d}'.format(rank))

    # 创建模型 (仅 Generator，无 Discriminator)
    generator = MUSE(h).to(device)

    if rank == 0:
        print(generator)
        num_params = 0
        for p in generator.parameters():
            num_params += p.numel()
        print("Generator Parameters : ", num_params)
        os.makedirs(a.checkpoint_path, exist_ok=True)
        os.makedirs(os.path.join(a.checkpoint_path, 'logs'), exist_ok=True)
        print("checkpoints directory : ", a.checkpoint_path)

    if os.path.isdir(a.checkpoint_path):
        cp_g = scan_checkpoint(a.checkpoint_path, 'g_')

    steps = 0
    last_epoch = -1
    if cp_g is not None:
        state_dict_g = load_checkpoint(cp_g, device)
        generator.load_state_dict(state_dict_g['generator'])
        steps = state_dict_g.get('steps', 0) + 1
        last_epoch = state_dict_g.get('epoch', -1)

    if h.num_gpus > 1:
        generator = DistributedDataParallel(generator, device_ids=[rank], find_unused_parameters=True).to(device)

    optim_g = torch.optim.AdamW(generator.parameters(), h.learning_rate, betas=[h.adam_b1, h.adam_b2])

    if cp_g is not None and 'optim_g' in state_dict_g:
        optim_g.load_state_dict(state_dict_g['optim_g'])

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=h.lr_decay, last_epoch=last_epoch)

    # 创建联合损失函数
    criterion = CombinedLoss(
        lambda_spectral=h.get('lambda_spectral', 0.4),
        lambda_sisnr=h.get('lambda_sisnr', 0.2),
        lambda_stft=h.get('lambda_stft', 0.4),
        lambda_mag=h.get('lambda_mag', 0.9),
        lambda_pha=h.get('lambda_pha', 0.3),
        lambda_com=h.get('lambda_com', 0.1)
    ).to(device)

    training_indexes, validation_indexes = get_dataset_filelist(a)

    trainset = Dataset(training_indexes, a.input_clean_wavs_dir, a.input_noisy_wavs_dir,
                       h.segment_size, h.n_fft, h.hop_size, h.win_size, h.sampling_rate, h.compress_factor,
                       split=True, n_cache_reuse=0, shuffle=False if h.num_gpus > 1 else True, device=device)

    train_sampler = DistributedSampler(trainset) if h.num_gpus > 1 else None

    train_loader = DataLoader(trainset, num_workers=h.num_workers, shuffle=False,
                              sampler=train_sampler,
                              batch_size=h.batch_size,
                              pin_memory=True,
                              drop_last=True)
    if rank == 0:
        validset = Val_Dataset(validation_indexes, a.input_val_clean_wavs_dir, a.input_val_noisy_wavs_dir,
                           h.segment_size, h.n_fft, h.hop_size, h.win_size, h.sampling_rate, h.compress_factor,
                           split=False, shuffle=False, n_cache_reuse=0, device=device)

        validation_loader = DataLoader(validset, num_workers=h.num_workers, shuffle=False,
                                       sampler=None,
                                       batch_size=1,
                                       pin_memory=True,
                                       drop_last=True)

        sw = SummaryWriter(os.path.join(a.checkpoint_path, 'logs'))

    generator.train()

    # 注册 Ctrl+C 信号处理
    signal.signal(signal.SIGINT, _save_on_interrupt)

    for epoch in range(max(0, last_epoch), a.training_epochs):
        if rank == 0:
            start = time.time()
            print("Epoch: {}".format(epoch + 1))

        if h.num_gpus > 1:
            train_sampler.set_epoch(epoch)

        for i, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{a.training_epochs}")):
            if rank == 0:
                start_b = time.time()

            clean_audio, clean_mag, clean_pha, clean_com, noisy_audio, noisy_mag, noisy_pha = batch
            clean_audio = clean_audio.to(device, non_blocking=True)
            clean_mag = clean_mag.to(device, non_blocking=True)
            clean_pha = clean_pha.to(device, non_blocking=True)
            clean_com = clean_com.to(device, non_blocking=True)
            noisy_audio = noisy_audio.to(device, non_blocking=True)
            noisy_mag = noisy_mag.to(device, non_blocking=True)
            noisy_pha = noisy_pha.to(device, non_blocking=True)

            # 前向传播
            mag_g, pha_g, com_g = generator(noisy_mag, noisy_pha)

            # 增强语音波形 (用于 SI-SNR 和 STFT loss)
            audio_g = mag_pha_istft(mag_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)

            # 计算联合损失
            optim_g.zero_grad()
            loss_gen_all, loss_dict = criterion(
                clean_audio, audio_g,
                clean_mag, mag_g,
                clean_pha, pha_g,
                clean_com, com_g
            )

            # 额外的相位损失 (MUSE 原有)
            loss_ip, loss_gd, loss_iaf = phase_losses(clean_pha, pha_g, h)
            loss_pha = loss_ip + loss_gd + loss_iaf
            loss_gen_all = loss_gen_all + h.get('lambda_pha', 0.3) * loss_pha
            loss_dict['pha'] = loss_pha.item()

            loss_gen_all.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=h.get('grad_clip', 5.0))
            optim_g.step()

            # 更新中断保存状态
            _interrupt_state.update({
                'generator': generator.module if h.num_gpus > 1 else generator,
                'optim_g': optim_g, 'steps': steps, 'epoch': epoch,
                'checkpoint_path': a.checkpoint_path
            })

            if rank == 0:
                # 日志输出
                if steps % a.stdout_interval == 0:
                    print('Steps : {:d}, Loss: {:4.3f}, '
                          'Spectral: {:4.3f}, SI-SNR: {:4.3f}, STFT: {:4.3f}, '
                          'Mag: {:4.3f}, Pha: {:4.3f}, Com: {:4.3f}, s/b: {:4.3f}'.format(
                              steps, loss_dict['total'],
                              loss_dict['spectral'], loss_dict['sisnr'], loss_dict['stft'],
                              loss_dict['mag'], loss_dict['pha'], loss_dict['com'],
                              time.time() - start_b))

                # 保存 checkpoint
                if steps % a.checkpoint_interval == 0 and steps != 0:
                    checkpoint_path = "{}/g_{:08d}".format(a.checkpoint_path, steps)
                    save_checkpoint(checkpoint_path,
                                    {'generator': (generator.module if h.num_gpus > 1 else generator).state_dict(),
                                     'optim_g': optim_g.state_dict(), 'steps': steps, 'epoch': epoch})

                # Tensorboard 日志
                if steps % a.summary_interval == 0:
                    sw.add_scalar("Training/Total Loss", loss_dict['total'], steps)
                    sw.add_scalar("Training/Spectral Loss", loss_dict['spectral'], steps)
                    sw.add_scalar("Training/SI-SNR Loss", loss_dict['sisnr'], steps)
                    sw.add_scalar("Training/STFT Loss", loss_dict['stft'], steps)
                    sw.add_scalar("Training/Magnitude Loss", loss_dict['mag'], steps)
                    sw.add_scalar("Training/Phase Loss", loss_dict['pha'], steps)
                    sw.add_scalar("Training/Complex Loss", loss_dict['com'], steps)

                # 验证
                if steps % a.validation_interval == 0 and steps != 0:
                    torch.cuda.empty_cache()
                    generator.eval()
                    torch.cuda.empty_cache()
                    audios_r, audios_g = [], []
                    val_mag_err_tot = 0
                    val_pha_err_tot = 0
                    val_com_err_tot = 0
                    segment_size = h.segment_size
                    n_fft = h.n_fft
                    hop_size = h.hop_size
                    win_size = h.win_size
                    compress_factor = h.compress_factor

                    with torch.no_grad():
                        for j, batch in enumerate(tqdm(validation_loader, desc="Validating")):
                            clean_audio_v, noisy_audio_v = batch
                            clean_mag_v, clean_pha_v, clean_com_v = mag_pha_stft(
                                clean_audio_v, n_fft, hop_size, win_size, compress_factor)
                            noisy_audio_v = noisy_audio_v.to(device, non_blocking=True)
                            clean_audio_v = clean_audio_v.to(device, non_blocking=True)
                            clean_mag_v = clean_mag_v.to(device, non_blocking=True)
                            clean_pha_v = clean_pha_v.to(device, non_blocking=True)
                            clean_com_v = clean_com_v.to(device, non_blocking=True)

                            orig_size = noisy_audio_v.size(1)

                            # 分段处理长语音
                            if noisy_audio_v.size(1) >= segment_size:
                                num_segments = noisy_audio_v.size(1) // segment_size
                                last_segment_size = noisy_audio_v.size(1) % segment_size
                                if last_segment_size > 0:
                                    last_segment = noisy_audio_v[:, -segment_size:]
                                    noisy_audio_v = noisy_audio_v[:, :-last_segment_size]
                                    segments = list(torch.split(noisy_audio_v, segment_size, dim=1))
                                    segments.append(last_segment)
                                    reshapelast = 1
                                else:
                                    segments = torch.split(noisy_audio_v, segment_size, dim=1)
                                    reshapelast = 0
                            else:
                                padded_zeros = torch.zeros(1, segment_size - noisy_audio_v.size(1)).to(device)
                                noisy_audio_v = torch.cat((noisy_audio_v, padded_zeros), dim=1)
                                segments = [noisy_audio_v]
                                reshapelast = 0

                            processed_segments = []
                            for si, segment in enumerate(segments):
                                noisy_amp, noisy_pha_v, noisy_com_v = mag_pha_stft(
                                    segment, n_fft, hop_size, win_size, compress_factor)
                                amp_g, pha_g_v, com_g_v = generator(
                                    noisy_amp.to(device, non_blocking=True),
                                    noisy_pha_v.to(device, non_blocking=True))
                                audio_g_v = mag_pha_istft(amp_g, pha_g_v, n_fft, hop_size, win_size, compress_factor)
                                audio_g_v = audio_g_v.squeeze()
                                if reshapelast == 1 and si == len(segments) - 2:
                                    audio_g_v = audio_g_v[:-(segment_size - last_segment_size)]
                                processed_segments.append(audio_g_v)

                            processed_audio = torch.cat(processed_segments, dim=-1)
                            audio_g_v = processed_audio[:orig_size]

                            mag_g_v, pha_g_v, com_g_v = mag_pha_stft(
                                audio_g_v, n_fft, hop_size, win_size, compress_factor)
                            mag_g_v = mag_g_v.squeeze()
                            pha_g_v = torch.unsqueeze(pha_g_v, dim=0)
                            clean_mag_v = clean_mag_v.squeeze()
                            clean_com_v = clean_com_v.squeeze()

                            audios_r += torch.split(clean_audio_v, 1, dim=0)
                            audio_g_v = torch.unsqueeze(audio_g_v, dim=0)
                            audios_g += torch.split(audio_g_v, 1, dim=0)

                            val_mag_err_tot += F.mse_loss(clean_mag_v, mag_g_v).item()
                            val_ip_err, val_gd_err, val_iaf_err = phase_losses(clean_pha_v, pha_g_v, h)
                            val_pha_err_tot += (val_ip_err + val_gd_err + val_iaf_err).item()
                            val_com_err_tot += F.mse_loss(clean_com_v, com_g_v).item()

                        val_mag_err = val_mag_err_tot / (j + 1)
                        val_pha_err = val_pha_err_tot / (j + 1)
                        val_com_err = val_com_err_tot / (j + 1)
                        val_pesq = pesq_score(audios_r, audios_g, h).item()
                        print('Steps : {:d}, PESQ Score: {:4.3f}, s/b: {:4.3f}'.format(
                            steps, val_pesq, time.time() - start_b))
                        sw.add_scalar("Validation/PESQ Score", val_pesq, steps)
                        sw.add_scalar("Validation/Magnitude Loss", val_mag_err, steps)
                        sw.add_scalar("Validation/Phase Loss", val_pha_err, steps)
                        sw.add_scalar("Validation/Complex Loss", val_com_err, steps)

                    generator.train()

            steps += 1

        scheduler_g.step()

        if rank == 0:
            print('Time taken for epoch {} is {} sec\n'.format(epoch + 1, int(time.time() - start)))


def main():
    print('Initializing Training Process..')

    parser = argparse.ArgumentParser()
    parser.add_argument('--group_name', default=None)
    parser.add_argument('--input_clean_wavs_dir', default='../data/voicebank/train/clean')
    parser.add_argument('--input_noisy_wavs_dir', default='../data/voicebank/train/noisy')
    parser.add_argument('--input_val_clean_wavs_dir', default='../data/voicebank/test/clean')
    parser.add_argument('--input_val_noisy_wavs_dir', default='../data/voicebank/test/noisy')
    parser.add_argument('--input_training_file', default='VoiceBank+DEMAND/training.txt')
    parser.add_argument('--input_validation_file', default='VoiceBank+DEMAND/test.txt')
    parser.add_argument('--checkpoint_path', default='lddt_se_checkpoints')
    parser.add_argument('--config', default='')
    parser.add_argument('--training_epochs', default=200, type=int)
    parser.add_argument('--stdout_interval', default=5, type=int)
    parser.add_argument('--checkpoint_interval', default=5000, type=int)
    parser.add_argument('--summary_interval', default=100, type=int)
    parser.add_argument('--validation_interval', default=1447, type=int)

    a = parser.parse_args()

    with open(a.config) as f:
        data = f.read()

    json_config = json.loads(data)
    h = AttrDict(json_config)
    build_env(a.config, 'config.json', a.checkpoint_path)

    torch.manual_seed(h.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
        h.num_gpus = torch.cuda.device_count()
        h.batch_size = int(h.batch_size / h.num_gpus)
        print('Batch size per GPU :', h.batch_size)
    else:
        pass

    if h.num_gpus > 1:
        mp.spawn(train, nprocs=h.num_gpus, args=(a, h,))
    else:
        train(0, a, h)


if __name__ == '__main__':
    main()
