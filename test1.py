"""
CPU vs GPU Benchmark - Jetson Nano
Lab: CPU vs GPU for Computer Vision
"""

# ─────────────────────────────────────────────
# STEP 1: Imports
# ─────────────────────────────────────────────
import torch
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import time
import csv
import os
import platform

# ─────────────────────────────────────────────
# STEP 2: Select device (CPU or GPU)
# ─────────────────────────────────────────────
FORCE_CPU = False  # Cambia a True si quieres forzar el uso de CPU

def get_device():
    if FORCE_CPU:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"

device = get_device()
print("=" * 50)
print(f"Using device: {device}")
print("=" * 50)

# ─────────────────────────────────────────────
# Hardware info
# ─────────────────────────────────────────────
def get_cpu_name():
    try:
        system = platform.system()
        if system == "Windows":
            return platform.processor()
        elif system == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":")[1].strip()
        return platform.processor() or platform.machine()
    except Exception:
        return "Unknown CPU"

def get_gpu_info(device):
    gpu_name = "No dedicated GPU detected"
    gpu_cores = "N/A"
    try:
        if device == "cuda" and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_cores = props.multi_processor_count
    except Exception:
        pass
    return gpu_name, gpu_cores

cpu_name  = get_cpu_name()
cpu_cores = os.cpu_count()
gpu_name, gpu_cores = get_gpu_info(device)

print(f"\nOS        : {platform.system()}")
print(f"CPU       : {cpu_name}")
print(f"CPU cores : {cpu_cores}")
print(f"GPU       : {gpu_name}")
print(f"GPU cores : {gpu_cores}")

# ─────────────────────────────────────────────
# STEP 3: Model setup (ResNet18 → CIFAR-10)
# ─────────────────────────────────────────────
print("\n[Step 3] Loading ResNet18 model...")
model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, 10)
model = model.to(device)

# ─────────────────────────────────────────────
# STEP 4: Random data benchmark (inference)
# ─────────────────────────────────────────────
def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()

print("\n[Step 4] Running inference benchmark (random data)...")
x = torch.randn(32, 3, 224, 224).to(device)

# Warm-up
model.eval()
with torch.no_grad():
    for _ in range(10):
        _ = model(x)

start = time.time()
with torch.no_grad():
    for _ in range(50):
        _ = model(x)
sync(device)
end = time.time()

latency    = (end - start) / 50
throughput = 50 / (end - start)

print(f"  Latency    : {latency:.6f} s")
print(f"  Throughput : {throughput:.4f} iterations/s")

# ─────────────────────────────────────────────
# STEP 5: CIFAR-10 training benchmark
# ─────────────────────────────────────────────
print("\n[Step 5] Downloading CIFAR-10 and training (1 partial epoch)...")
transform  = transforms.ToTensor()
trainset   = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform
)
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=32, shuffle=True
)

model.train()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
criterion = torch.nn.CrossEntropyLoss()

correct = 0
total   = 0
start   = time.time()

for i, (images, labels) in enumerate(trainloader):
    images, labels = images.to(device), labels.to(device)

    optimizer.zero_grad()
    outputs = model(images)
    loss    = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    _, predicted = torch.max(outputs, 1)
    total   += labels.size(0)
    correct += (predicted == labels).sum().item()

    if i > 20:
        break

sync(device)
end = time.time()

training_time = end - start
accuracy      = 100 * correct / total

print(f"  Training time : {training_time:.4f} s")
print(f"  Accuracy      : {accuracy:.2f} %")

# ─────────────────────────────────────────────
# STEP 6: Results table and CSV export
# ─────────────────────────────────────────────
print("\n[Step 6] Saving results to benchmark_results.csv ...")
device_type     = "cpu" if device == "cpu" else "gpu"
hardware_detail = f"CPU: {cpu_name} | GPU: {gpu_name}"

csv_file = "benchmark_results.csv"
fieldnames = [
    "device", "hardware_detail", "cpu_cores", "gpu_name",
    "gpu_cores", "latency", "throughput", "training_time", "accuracy"
]
row = {
    "device":          device_type,
    "hardware_detail": hardware_detail,
    "cpu_cores":       cpu_cores,
    "gpu_name":        gpu_name,
    "gpu_cores":       gpu_cores,
    "latency":         f"{latency:.6f}",
    "throughput":      f"{throughput:.4f}",
    "training_time":   f"{training_time:.4f}",
    "accuracy":        f"{accuracy:.2f}",
}

file_exists = os.path.exists(csv_file)
with open(csv_file, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if not file_exists:
        writer.writeheader()
    writer.writerow(row)

print("\n" + "=" * 50)
print("BENCHMARK RESULTS")
print("=" * 50)
print(" | ".join(fieldnames))
print(" | ".join(str(row[k]) for k in fieldnames))
print(f"\nResults saved to: {csv_file}")
print("=" * 50)