# Copyright (c) 2021, Xintao Wang. All rights reserved.
# Licensed under the BSD 3-Clause License; see LICENSE.Real-ESRGAN.
# Modified from Real-ESRGAN: fixed CPU x4 degradation without augmentation or sharpening.
import math
import random
import numpy as np
import torch
import yaml
from torch.nn import functional as F
from scalesr.data.degradations import (
    DiffJPEG,
    circular_lowpass_kernel,
    random_mixed_kernels,
    random_add_gaussian_noise_pt,
    random_add_poisson_noise_pt,
    filter2D,
    img2tensor,
)


def skip_unused_draws():
    np.random.uniform()
    np.random.uniform()


class Degradation:
    def __init__(self, path):
        with open(path) as handle:
            self.opt = yaml.safe_load(handle)
        self.device = torch.device("cpu")
        for key in (
            "kernel_list",
            "kernel_prob",
            "blur_sigma",
            "betag_range",
            "betap_range",
            "sinc_prob",
            "kernel_list2",
            "kernel_prob2",
            "blur_sigma2",
            "betag_range2",
            "betap_range2",
            "sinc_prob2",
            "final_sinc_prob",
        ):
            setattr(self, key, self.opt["kernel_info"][key])
        self.kernel_range = [2 * v + 1 for v in range(3, 11)]
        self.pulse_tensor = torch.zeros(21, 21).float()
        self.pulse_tensor[10, 10] = 1
        self.kernel_max = 21
        self.kernel_mid = 13
        self.jpeger = DiffJPEG()

    def random_kernels(self):
        kernel_size = random.choice(self.kernel_range)
        if np.random.uniform() < self.sinc_prob:
            if kernel_size < self.kernel_mid:
                omega_c = np.random.uniform(np.pi / 3, np.pi)
            else:
                omega_c = np.random.uniform(np.pi / 5, np.pi)
            kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
        else:
            kernel = random_mixed_kernels(
                self.kernel_list,
                self.kernel_prob,
                kernel_size,
                self.blur_sigma,
                self.blur_sigma,
                [-math.pi, math.pi],
                self.betag_range,
                self.betap_range,
            )
        pad_size = (self.kernel_max - kernel_size) // 2
        kernel = np.pad(kernel, ((pad_size, pad_size), (pad_size, pad_size)))
        kernel_size = random.choice(self.kernel_range)
        if np.random.uniform() < self.sinc_prob2:
            if kernel_size < self.kernel_mid:
                omega_c = np.random.uniform(np.pi / 3, np.pi)
            else:
                omega_c = np.random.uniform(np.pi / 5, np.pi)
            kernel2 = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
        else:
            kernel2 = random_mixed_kernels(
                self.kernel_list2,
                self.kernel_prob2,
                kernel_size,
                self.blur_sigma2,
                self.blur_sigma2,
                [-math.pi, math.pi],
                self.betag_range2,
                self.betap_range2,
            )
        pad_size = (self.kernel_max - kernel_size) // 2
        kernel2 = np.pad(kernel2, ((pad_size, pad_size), (pad_size, pad_size)))
        if np.random.uniform() < self.final_sinc_prob:
            kernel_size = random.choice(self.kernel_range)
            omega_c = np.random.uniform(np.pi / 3, np.pi)
            sinc_kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=self.kernel_max)
            sinc_kernel = torch.FloatTensor(sinc_kernel)
        else:
            sinc_kernel = self.pulse_tensor
        kernel = torch.FloatTensor(kernel)
        kernel2 = torch.FloatTensor(kernel2)
        return kernel, kernel2, sinc_kernel

    @torch.no_grad()
    def degrade_process(self, img_gt):
        img_gt = img2tensor(img_gt).unsqueeze(0)
        kernel1, kernel2, sinc_kernel = self.random_kernels()
        img_gt, kernel1, kernel2, sinc_kernel = (
            img_gt.to(self.device),
            kernel1.to(self.device),
            kernel2.to(self.device),
            sinc_kernel.to(self.device),
        )
        ori_h, ori_w = img_gt.size()[2:4]
        scale_final = 4
        out = filter2D(img_gt, kernel1)
        updown_type = random.choices(["up", "down", "keep"], self.opt["resize_prob"])[0]
        if updown_type == "up":
            scale = np.random.uniform(1, self.opt["resize_range"][1])
        elif updown_type == "down":
            scale = np.random.uniform(self.opt["resize_range"][0], 1)
        else:
            scale = 1
        mode = random.choice(["area", "bilinear", "bicubic"])
        out = F.interpolate(out, scale_factor=scale, mode=mode)
        gray_noise_prob = self.opt["gray_noise_prob"]
        if np.random.uniform() < self.opt["gaussian_noise_prob"]:
            out = random_add_gaussian_noise_pt(
                out, sigma_range=self.opt["noise_range"], gray_prob=gray_noise_prob
            )
        else:
            out = random_add_poisson_noise_pt(
                out, scale_range=self.opt["poisson_scale_range"], gray_prob=gray_noise_prob
            )
        jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt["jpeg_range"])
        out = torch.clamp(out, 0, 1)
        out = self.jpeger(out, quality=jpeg_p)
        if np.random.uniform() < self.opt["second_blur_prob"]:
            out = filter2D(out, kernel2)
        updown_type = random.choices(["up", "down", "keep"], self.opt["resize_prob2"])[0]
        if updown_type == "up":
            scale = np.random.uniform(1, self.opt["resize_range2"][1])
        elif updown_type == "down":
            scale = np.random.uniform(self.opt["resize_range2"][0], 1)
        else:
            scale = 1
        mode = random.choice(["area", "bilinear", "bicubic"])
        out = F.interpolate(
            out,
            size=(int(ori_h / scale_final * scale), int(ori_w / scale_final * scale)),
            mode=mode,
        )
        gray_noise_prob = self.opt["gray_noise_prob2"]
        if np.random.uniform() < self.opt["gaussian_noise_prob2"]:
            out = random_add_gaussian_noise_pt(
                out, sigma_range=self.opt["noise_range2"], gray_prob=gray_noise_prob
            )
        else:
            out = random_add_poisson_noise_pt(
                out, scale_range=self.opt["poisson_scale_range2"], gray_prob=gray_noise_prob
            )
        if np.random.uniform() < 0.5:
            mode = random.choice(["area", "bilinear", "bicubic"])
            out = F.interpolate(out, size=(ori_h // scale_final, ori_w // scale_final), mode=mode)
            out = filter2D(out, sinc_kernel)
            jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt["jpeg_range2"])
            out = torch.clamp(out, 0, 1)
            out = self.jpeger(out, quality=jpeg_p)
        else:
            jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt["jpeg_range2"])
            out = torch.clamp(out, 0, 1)
            out = self.jpeger(out, quality=jpeg_p)
            mode = random.choice(["area", "bilinear", "bicubic"])
            out = F.interpolate(out, size=(ori_h // scale_final, ori_w // scale_final), mode=mode)
            out = filter2D(out, sinc_kernel)
        skip_unused_draws()
        mode = random.choice(["area", "bilinear", "bicubic"])
        out = F.interpolate(out, size=(ori_h, ori_w), mode=mode)
        img_lq = torch.clamp((out * 255.0).round(), 0, 255) / 255.0
        return img_lq
