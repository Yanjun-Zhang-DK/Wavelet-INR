import torch
import torch.nn as nn
from thop import profile, clever_format
import time
from waveletinr import EWT

def measure_gpu_memory(model, input_shape, device='cuda'):
    model = model.to(device)

    # 清空GPU缓存
    if device == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # 前向传播前内存
    memory_before = torch.cuda.memory_allocated() if device == 'cuda' else 0

    # 前向传播
    dummy_input = torch.randn(input_shape).to(device)
    output = model(dummy_input)

    # 前向传播后内存
    memory_after = torch.cuda.memory_allocated() if device == 'cuda' else 0
    peak_memory = torch.cuda.max_memory_allocated() if device == 'cuda' else 0

    return {
        'memory_before': memory_before / 1024 ** 2,  # MB
        'memory_after': memory_after / 1024 ** 2,  # MB
        'peak_memory': peak_memory / 1024 ** 2,  # MB
        'activation_memory': (memory_after - memory_before) / 1024 ** 2  # MB
    }

def measure_inference_time(model, input_shape, device='cuda', iterations=100):
    model = model.to(device)
    model.eval()

    # 预热
    dummy_input = torch.randn(input_shape).to(device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    # 正式测量
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.time()

    with torch.no_grad():
        for _ in range(iterations):
            _ = model(dummy_input)

    torch.cuda.synchronize() if device == 'cuda' else None
    end_time = time.time()

    avg_time = (end_time - start_time) / iterations
    return avg_time


def comprehensive_model_analysis(model, input_shape, device='cuda'): # device='cuda'
    """综合评估模型性能"""
    results = {}
    model = model.to(device)
    model.eval()

    # 测量推理时间
    """inference_time = measure_inference_time(model, input_shape, device)
    results['Inference_Time_s'] = inference_time"""

    # 计算FLOPs和Params
    dummy_input = torch.randn(input_shape).to(device)

    flops, params = profile(model, inputs=(dummy_input,))
    results['FLOPs'] = flops
    results['Params'] = params

    # 测量GPU内存
    """memory_info = measure_gpu_memory(model, input_shape, device)
    results.update(memory_info)"""



    return results

if __name__ == '__main__':
    model = EWT()
    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    torch.set_grad_enabled(False)
    # 使用示例
    analysis = comprehensive_model_analysis(model, (1, 1, 64, 64))
    for key, value in analysis.items():
        print(f"{key}: {value}")